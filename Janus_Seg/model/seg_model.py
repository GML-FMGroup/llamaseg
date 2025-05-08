import torch
from torch.nn import functional as F


# Separate train
def train_forward(
    self,
    seg_input_ids=None,
    seg_attention_mask=None,
    seg_pixel_values=None,
    seg_images_seq_mask=None,
    seg_images_emb_mask=None,
    seg_output_mask_ids=None,
    lm_input_ids=None,
    lm_attention_mask=None,
    lm_pixel_values=None,
    lm_images_seq_mask=None,
    lm_images_emb_mask=None,
    lm_labels=None,
    **kwargs,
):
    kwargs.pop("return_dict", None)
    # kwargs.pop("sft_format", None)
    kwargs.pop("input_ids", None)
    kwargs.pop("attention_mask", None)
    kwargs.pop("labels", None)
    kwargs.pop("inputs_embeds", None)
    kwargs.pop("output_hidden_states", None)
    if seg_input_ids is not None:
        mask_embeds = self.prepare_gen_img_embeds(seg_output_mask_ids[:, :-1])
        seg_cond_embeds = self.prepare_inputs_embeds(
            input_ids=seg_input_ids,
            pixel_values=seg_pixel_values,
            images_seq_mask=seg_images_seq_mask,
            images_emb_mask=seg_images_emb_mask,
        )
        seg_inputs_embeds = torch.cat([seg_cond_embeds, mask_embeds], dim=1)

        assert seg_attention_mask.shape == seg_inputs_embeds.shape[:-1], f"{seg_attention_mask.shape} {seg_inputs_embeds.shape}"
        seg_outputs = self.language_model(
            input_ids=None,
            inputs_embeds=seg_inputs_embeds,
            attention_mask=seg_attention_mask,
            labels=None,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )
        gen_logits = self.gen_head(seg_outputs.hidden_states[-1])[:, -576:]
        gen_loss = F.cross_entropy(gen_logits.reshape(-1, 16384).contiguous(), seg_output_mask_ids.reshape(-1).contiguous())
    else:
        gen_logits = None
        dirty_embeds = self.prepare_gen_img_embeds(torch.tensor([[1]], device=lm_labels.device).long())
        seg_outputs = self.language_model(
            input_ids=None,
            inputs_embeds=dirty_embeds,
            attention_mask=None,
            labels=None,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )
        gen_loss = self.gen_head(seg_outputs.hidden_states[-1][0, 0]).mean() * 0



    if lm_input_ids is not None:
        assert lm_input_ids.shape == lm_labels.shape, f"{lm_input_ids.shape} {lm_labels.shape}"
        lm_input_embeds = self.prepare_inputs_embeds(
                input_ids=lm_input_ids,
                pixel_values=lm_pixel_values,
                images_seq_mask=lm_images_seq_mask,
                images_emb_mask=lm_images_emb_mask,
            )
        lm_outputs = self.language_model(
            input_ids=None,
            inputs_embeds=lm_input_embeds,
            attention_mask=lm_attention_mask,
            labels=lm_labels,
            output_hidden_states=True,
            return_dict=True,
            **kwargs,
        )
    else:
        lm_outputs = {
            "logits": None,
            "loss": self.language_model.lm_head(seg_outputs.hidden_states[-1][0, 0]).mean() * 0
        }

    outputs = {
        "gen_logits": gen_logits,
        "gen_loss": gen_loss,
        "logits": lm_outputs['logits'],
        "loss": lm_outputs['loss'],
    }
    # print(outputs)

    return outputs