import os
import os.path as osp
import json
import numpy as np

import torch
from torch.utils.data import Dataset
from PIL import Image


class SegmentDataset(Dataset):
    def __init__(self, args, transform):
        valid_file_path = []
        selected_dataset = args.selected_dataset.split('|')
        # collect valid jsonl file path
        for lst_name in sorted(os.listdir(args.jsonl_path)):
            if not lst_name.endswith('.jsonl'):
                continue
            if selected_dataset != '' and not lst_name[:-6].split('_')[0] in selected_dataset:
                continue
            file_path = osp.join(args.jsonl_path, lst_name)
            valid_file_path.append(file_path)           

        printn('valid_file_path', valid_file_path)

        train_data = []
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                current_dataset = osp.basename(file_path)[:-6].split('_')[0]
                for line_idx, line in enumerate(file):
                    data = json.loads(line)
                    train_data.append({
                        "image_id": data["image_id"], # 000000455401
                        "mask_id": data["mask_id"], # 5_0
                        "text": data["text"],
                        "mask_name": data["mask_name"],
                        "dataset": current_dataset
                    })

        self.train_data = train_data
        self.transform = transform

        self.text_feat_path = osp.join("/".join(args.jsonl_path.split('/')[:-1]), 't5_text_feature')
        # self.input_image_code_path = self.text_feat_path.replace("t5_text_feature", f"image_code_{args.image_size}")
        self.input_image_path = self.text_feat_path.replace("t5_text_feature", f"image_{args.image_size}")
        self.output_mask_code_path = self.text_feat_path.replace("t5_text_feature", f"mask_code_{args.image_size}")
        self.output_mask_image_path = self.text_feat_path.replace("t5_text_feature", f"mask_{args.image_size}")
        self.image_size = args.image_size
        latent_size = args.image_size // args.downsample_size
        self.code_len = latent_size ** 2
        self.text_feature_max_len = args.text_token_num
        self.text_feature_dim = args.text_feature_dim
        self.max_seq_length = self.text_feature_max_len + self.code_len * 2 + 2

    def __len__(self):
        return len(self.train_data)

    def dummy_data(self):
        input_image = torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)
        output_mask_code = torch.zeros((1, self.code_len)).long()
        text_feat_padding = torch.zeros((1, self.text_feature_max_len, self.text_feature_dim))
        attn_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool)).unsqueeze(0)
        valid = 0
        return output_mask_code, input_image, text_feat_padding, attn_mask, valid

    def __getitem__(self, index):
        current_data = self.train_data[index]
        # iuput_image_code_path = osp.join(self.input_image_code_path, current_data["dataset"], f"{current_data['image_id']}.npy")
        input_image_path = osp.join(self.input_image_path, current_data["dataset"], f"{current_data['image_id']}.jpg")
        iuput_text_feat_path = osp.join(self.text_feat_path, current_data["dataset"], f"{current_data['mask_id']}.npy")
        output_mask_code_path = osp.join(self.output_mask_code_path, current_data["dataset"], f"{current_data['mask_id']}.npy")
        # output_mask_image_path = osp.join(self.output_mask_image_path, current_data["dataset"], f"{current_data['mask_name']}")
        
        text_feat_padding = torch.zeros((1, self.text_feature_max_len, self.text_feature_dim))
        if osp.isfile(iuput_text_feat_path):
            try:
                text_feat = torch.from_numpy(np.load(iuput_text_feat_path))
                text_feat_len = text_feat.shape[1] 
                feat_len = min(self.text_feature_max_len, text_feat_len)
                text_feat_padding[:, -feat_len:] = text_feat[:, :feat_len]
            except:
                print('dummy_data: text_feat = torch.from_numpy(np.load(iuput_text_feat_path))')
                output_mask_code, input_image, text_feat_padding, attn_mask, valid = self.dummy_data()
        else:
            print('dummy_data: if osp.isfile(iuput_text_feat_path):')
            print('iuput_text_feat_path: ', iuput_text_feat_path)
            output_mask_code, input_image, text_feat_padding, attn_mask, valid = self.dummy_data()

        
        if osp.isfile(output_mask_code_path):
            try:
                output_mask_code = torch.from_numpy(np.load(output_mask_code_path)).long()
            except:
                print('dummy_data: output_mask_code = torch.from_numpy(np.load(output_mask_code_path))')
                output_mask_code, input_image, text_feat_padding, attn_mask, valid = self.dummy_data()
        else:
            print('dummy_data: if osp.isfile(output_mask_code_path):')
            print('output_mask_code_path: ', output_mask_code_path)
            output_mask_code, input_image, text_feat_padding, attn_mask, valid = self.dummy_data()

        
        if osp.isfile(input_image_path):
            try:
                input_image = Image.open(input_image_path).convert("RGB")    
                if self.transform is not None:
                    input_image = self.transform(input_image)
                
                feat_len = self.code_len + feat_len + 2
                emb_mask = torch.zeros((self.text_feature_max_len + self.code_len + 2,))
                emb_mask[-feat_len:] = 1
                attn_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length))
                T = self.text_feature_max_len + self.code_len + 2
                attn_mask[:, :T] = attn_mask[:, :T] * emb_mask.unsqueeze(0)
                eye_matrix = torch.eye(self.max_seq_length, self.max_seq_length)
                attn_mask = attn_mask * (1 - eye_matrix) + eye_matrix
                # 决定是否对图片采用双向attention
                # attn_mask[self.text_feature_max_len+1:self.vq_feature_max_len+self.text_feature_max_len+1, self.text_feature_max_len+1:self.vq_feature_max_len+self.text_feature_max_len+1] = 1
                attn_mask = attn_mask.unsqueeze(0).to(torch.bool)
                valid = 1
            except:
                print('dummy_data: input_image = torch.from_numpy(np.load(input_image_path))')
                output_mask_code, input_image, text_feat_padding, attn_mask, valid = self.dummy_data()
        else:
            print('dummy_data: if osp.isfile(input_image_path):')
            print('input_image_path: ', input_image_path)
            output_mask_code, input_image, text_feat_padding, attn_mask, valid = self.dummy_data()
        
        # print('input_image', input_image.shape)
        # print('output_mask_code', output_mask_code.shape)
        # print('text_feat_padding dataset', text_feat_padding.shape)
        # print('attn_mask', attn_mask.shape)
        return output_mask_code, input_image, text_feat_padding, attn_mask, torch.tensor(valid), current_data['dataset'], current_data['mask_name'][:-4]


def build_segment_patchemb(args, transform):
    return SegmentDataset(args, transform)
