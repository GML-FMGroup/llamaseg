import os
import json
import numpy as np

import torch
from torch.utils.data import Dataset
from PIL import Image


class SegmentDataset(Dataset):
    def __init__(self, args, transform):
        img_path_list = []
        valid_file_path = []
        # collect valid jsonl file path
        for lst_name in sorted(os.listdir(args.data_path)):
            if not lst_name.endswith('.jsonl'):
                continue
            file_path = os.path.join(args.data_path, lst_name)
            valid_file_path.append(file_path)           
        
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                for line_idx, line in enumerate(file):
                    data = json.loads(line)
                    img_path = data['image_path']
                    code_dir = file_path.split('/')[-1].split('.')[0]
                    img_path_list.append((img_path, code_dir, data['id']))
                    # img_path_list.append((img_path, code_dir, line_idx))
        self.img_path_list = img_path_list
        self.transform = transform

        self.text_feat_path = args.text_feat_path
        self.sam_feat_path = args.text_feat_path.replace('text', 'sam')
        self.image_size = args.image_size
        latent_size = args.image_size // args.downsample_size
        self.code_len = latent_size ** 2
        self.text_feature_max_len = args.cls_token_num
        self.text_feature_dim = 2048
        self.sam_feature_max_len = 4096
        self.sam_feature_dim = 256
        self.max_seq_length = self.text_feature_max_len + self.sam_feature_max_len + self.code_len

    def __len__(self):
        return len(self.img_path_list)

    def dummy_data(self):
        img = torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)
        sam_feat_padding = torch.zeros((1, self.sam_feature_max_len, self.sam_feature_dim))
        text_feat_padding = torch.zeros((1, self.text_feature_max_len, self.text_feature_dim))
        attn_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool)).unsqueeze(0)
        valid = 0
        return img, sam_feat_padding, text_feat_padding, attn_mask, valid

    def __getitem__(self, index):
        img_path, code_dir, code_name = self.img_path_list[index]
        # print('------------------------------dataset segment sam-----------------------')
        # print('index', index)
        # print('img_path', img_path)
        # print('code_dir', code_dir)
        # print('code_name', code_name)

        try:
            img = Image.open(img_path).convert("RGB")                
        except:
            print('dummy_data: img = Image.open(img_path).convert("RGB")')
            img, sam_feat_padding, text_feat_padding, attn_mask, valid = self.dummy_data()
            return img, sam_feat_padding, text_feat_padding, attn_mask, torch.tensor(valid)

        if min(img.size) < self.image_size:
            print('dummy_data: if min(img.size) < self.image_size:')
            img, sam_feat_padding, text_feat_padding, attn_mask, valid = self.dummy_data()
            return img, sam_feat_padding, text_feat_padding, attn_mask, torch.tensor(valid)

        if self.transform is not None:
            img = self.transform(img)
        
        # 读取文本数据
        text_file = os.path.join(self.text_feat_path, code_dir, f"{code_name}.npy")
        text_feat_padding = torch.zeros((1, self.text_feature_max_len, self.text_feature_dim))
        if os.path.isfile(text_file):
            try:
                text_feat = torch.from_numpy(np.load(text_file))
                text_feat_len = text_feat.shape[1] 
                feat_len = min(self.text_feature_max_len, text_feat_len)
                text_feat_padding[:, -feat_len:] = text_feat[:, :feat_len]
            except:
                print('dummy_data: text_feat = torch.from_numpy(np.load(text_file))')
                img, sam_feat_padding, text_feat_padding, attn_mask, valid = self.dummy_data()
        else:
            print('dummy_data: if os.path.isfile(text_file):')
            print('text_file: ', text_file)
            img, sam_feat_padding, text_feat_padding, attn_mask, valid = self.dummy_data()

        # 读取图像数据，并和文本的长度结合，生成下三角attention矩阵
        sam_file = os.path.join(self.sam_feat_path, code_dir, f"{code_name}.npy")
        if os.path.isfile(sam_file):
            try:
                sam_feat = torch.from_numpy(np.load(sam_file)).flatten(2).permute(0, 2, 1)
                feat_len = self.sam_feature_max_len + feat_len
                sam_feat_padding = sam_feat
                emb_mask = torch.zeros((self.text_feature_max_len + self.sam_feature_max_len,))
                emb_mask[-feat_len:] = 1
                attn_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length))
                T = self.text_feature_max_len + self.sam_feature_max_len
                attn_mask[:, :T] = attn_mask[:, :T] * emb_mask.unsqueeze(0)
                eye_matrix = torch.eye(self.max_seq_length, self.max_seq_length)
                attn_mask = attn_mask * (1 - eye_matrix) + eye_matrix
                attn_mask = attn_mask.unsqueeze(0).to(torch.bool)
                valid = 1
            except:
                print('dummy_data: text_feat = torch.from_numpy(np.load(sam_file))')
                img, sam_feat_padding, text_feat_padding, attn_mask, valid = self.dummy_data()
        else:
            print('dummy_data: if os.path.isfile(sam_file):')
            print('sam_file: ', sam_file)
            img, sam_feat_padding, text_feat_padding, attn_mask, valid = self.dummy_data()
        
        return img, sam_feat_padding, text_feat_padding, attn_mask, torch.tensor(valid)


def build_segment_sam(args, transform):
    return SegmentDataset(args, transform)