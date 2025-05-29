import sys
sys.path.append('.')
sys.path.append('..')
from dataclasses import dataclass
from typing import Optional, List
import torch
import torch.nn as nn
from torch.nn import functional as F

from tokenizer.tokenizer_image.vq_model import VQ_models
from transformers import CLIPModel, CLIPProcessor, AutoModel, AutoProcessor


class IOModel(nn.Module):
    def __init__(self, args, device, precision):
        super().__init__()
        self.args = args
        self.latent_size = args.image_size // args.downsample_size
        self.code_len = self.latent_size ** 2
        self.device = device
        self.precision = precision
        self.max_seq_length = self.code_len * 2 + args.text_token_num + 2
        self.cond_token_num = self.max_seq_length - self.code_len

        if args.clip_model_name == 'CLIP':
            self.clip_processor = CLIPProcessor.from_pretrained(args.clip_model_path)
            self.clip_model = CLIPModel.from_pretrained(args.clip_model_path).to(precision).to(device)
            for param in self.clip_model.parameters():
                param.requires_grad_(False)
            self.clip_model.eval()
        elif args.clip_model_name == 'SigLIP':
            self.siglip_processor = AutoProcessor.from_pretrained(args.clip_model_path)
            self.siglip_model = AutoModel.from_pretrained(args.clip_model_path).to(precision).to(device)
            for param in self.siglip_model.parameters():
                param.requires_grad_(False)
            self.siglip_model.eval()

        self.vq_model = VQ_models[args.vq_model](
            codebook_size=args.codebook_size,
            codebook_embed_dim=args.codebook_embed_dim)
        self.vq_model.to(device)
        for param in self.vq_model.parameters():
            param.requires_grad_(False)
        self.vq_model.eval()
        checkpoint = torch.load(args.vq_ckpt, map_location="cpu")
        self.vq_model.load_state_dict(checkpoint["model"])
        del checkpoint

    def forward(
        self,
        output_masks: torch.Tensor, 
        input_images: torch.Tensor, 
        texts: List[str], 
        valid: Optional[torch.Tensor] = None, 
        training: bool = True,
    ):
        batch_size = output_masks.shape[0]
        output_masks = output_masks.to(self.device, non_blocking=True)
        with torch.no_grad():
            _, _, [_, _, indices] = self.vq_model.encode(output_masks)
            output_masks_codes = indices.reshape(batch_size, -1)

            if self.args.clip_model_name == 'CLIP':
                clip_inputs = self.clip_processor(text=texts, images=input_images, return_tensors="pt", padding=True)
                clip_outputs = self.clip_model(
                    input_ids=clip_inputs.input_ids.to(self.device),
                    attention_mask=clip_inputs.attention_mask.to(self.device),
                    pixel_values=clip_inputs.pixel_values.to(self.device),
                    output_hidden_states=True,
                )

                clip_attn_masks = clip_inputs.attention_mask
                clip_text_feats = clip_outputs.text_model_output.last_hidden_state
                input_text_feature, attn_masks = self.get_text_embeddings(clip_text_feats, clip_attn_masks, training)
                input_image_feature = clip_outputs.vision_model_output.last_hidden_state[:, 1:, :].to(self.precision)

            elif self.args.clip_model_name == 'SigLIP':
                siglip_inputs = self.siglip_processor(text=texts, images=input_images, return_tensors="pt", padding=True).to(self.device)
                siglip_outputs = self.siglip_model(
                    output_hidden_states=True,
                    **siglip_inputs,
                )

                siglip_attn_masks = (siglip_inputs.input_ids > 0)
                siglip_text_feats = siglip_outputs.text_model_output.last_hidden_state
                input_text_feature, attn_masks = self.get_text_embeddings(siglip_text_feats, siglip_attn_masks, training)
                input_image_feature = siglip_outputs.vision_model_output.last_hidden_state.to(self.precision)

        return output_masks_codes, input_image_feature, input_text_feature, attn_masks

    def get_text_embeddings(self, text_feats: torch.Tensor, attn_masks_from_pretrain_model: torch.Tensor, training: bool):
        attn_masks = []
        text_feat_paddings = []
        for caption_emb, emb_mask in zip(text_feats, attn_masks_from_pretrain_model):
            text_feat = caption_emb[:emb_mask.sum()]
            text_feat_padding = torch.zeros((self.args.text_token_num, self.args.text_feature_dim))
            text_feat_len = text_feat.shape[0]
            feat_len = min(self.args.text_token_num, text_feat_len)
            text_feat_padding[-feat_len:] = text_feat[:feat_len]

            if training:
                feat_len = self.code_len + feat_len + 2
                emb_mask = torch.zeros((self.cond_token_num,))
                emb_mask[-feat_len:] = 1
                attn_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length))
                T = self.cond_token_num
                attn_mask[:, :T] = attn_mask[:, :T] * emb_mask.unsqueeze(0)
                eye_matrix = torch.eye(self.max_seq_length, self.max_seq_length)
                attn_mask = attn_mask * (1 - eye_matrix) + eye_matrix
                attn_mask = attn_mask.unsqueeze(0).to(torch.bool)
            else:
                zero_num = self.args.text_token_num - feat_len
                one_num = self.max_seq_length - zero_num - self.code_len
                attn_mask = torch.cat([
                    torch.zeros(zero_num), 
                    torch.ones(one_num)
                ], dim=0)
            attn_masks.append(attn_mask)
            text_feat_paddings.append(text_feat_padding)
        attn_masks = torch.stack(attn_masks).to(self.device, non_blocking=True) # (bs, n_head, seq_len, seq_len)
        text_feat_paddings = torch.stack(text_feat_paddings).to(self.precision).to(self.device, non_blocking=True)
        return text_feat_paddings, attn_masks
