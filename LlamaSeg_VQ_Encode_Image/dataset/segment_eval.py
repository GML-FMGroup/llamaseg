import os
import os.path as osp
import json
import numpy as np

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

to_tensor = transforms.ToTensor()

class SegmentDataset(Dataset):
    def __init__(self, args, transform):
        valid_file_path = []
        selected_dataset = args.selected_dataset.split('|')
        # collect valid jsonl file path
        for lst_name in sorted(os.listdir(args.eval_jsonl_path)):
            if not lst_name.endswith('.jsonl'):
                continue
            if selected_dataset != '' and not lst_name[:-6].split('_')[0] in selected_dataset:
                continue
            file_path = osp.join(args.eval_jsonl_path, lst_name)
            valid_file_path.append(file_path)           

        print('\nvalid_file_path', valid_file_path)
      
        train_data = []
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                current_dataset = osp.basename(file_path)[:-6].split('_')[0]
                for line_idx, line in enumerate(file):
                    data = json.loads(line)
                    if not osp.exists(f"/data/dengjiru/data/LMG_valdata_1216/image_256/ade20k/{data['image_id']}.jpg"):
                        continue
                    train_data.append({
                        "image_id": data["image_id"], # 000000455401 这种形式
                        "mask_id": data["mask_id"], # 5_0 的形式
                        "text": data["text"],
                        "mask_name": data["mask_name"],
                        "object_name": data["object_name"],
                        "original_image_size": data["original_image_size"],
                        "dataset": current_dataset
                    })

        self.train_data = train_data
        self.transform = transform

        self.text_feat_path = osp.join("/".join(args.eval_jsonl_path.split('/')[:-1]), 't5_text_feature')
        self.input_image_code_path = self.text_feat_path.replace("t5_text_feature", f"image_code_{args.image_size}")
        self.input_image_path = self.text_feat_path.replace("t5_text_feature", f"image_{args.image_size}")
        self.output_mask_code_path = self.text_feat_path.replace("t5_text_feature", f"mask_code_{args.image_size}")
        self.output_mask_image_path = self.text_feat_path.replace("t5_text_feature", f"mask_{args.image_size}")
        # self.output_mask_image_path = self.text_feat_path.replace("t5_text_feature", f"original_mask")
        self.image_size = args.image_size
        latent_size = args.image_size // args.downsample_size
        self.code_len = latent_size ** 2
        self.text_feature_max_len = args.text_token_num
        self.text_feature_dim = args.text_feature_dim
        self.max_seq_length = self.text_feature_max_len + self.code_len * 2 + 2
  

    def __len__(self):
        return len(self.train_data)

    def dummy_data(self):
        # input_image = torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)
        input_image_code = torch.zeros((self.code_len)).long()
        output_mask_code = torch.zeros((self.code_len)).long()
        output_mask_image = torch.zeros((self.image_size, self.image_size), dtype=torch.float32)
        text_feat_padding = torch.zeros((self.text_feature_max_len, self.text_feature_dim))
        attn_mask = torch.zeros(1, self.max_seq_length, dtype=torch.bool)
        return output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask

    def __getitem__(self, index):
        current_data = self.train_data[index]
        iuput_image_code_path = osp.join(self.input_image_code_path, current_data["dataset"], f"{current_data['image_id']}.npy")
        # input_image_path = osp.join(self.input_image_path, current_data["dataset"], f"{current_data['image_id']}.jpg")
        iuput_text_feat_path = osp.join(self.text_feat_path, current_data["dataset"], f"{current_data['mask_id']}.npy")
        output_mask_code_path = osp.join(self.output_mask_code_path, current_data["dataset"], f"{current_data['mask_id']}.npy")
        output_mask_image_path = osp.join(self.output_mask_image_path, current_data["dataset"], f"{current_data['mask_name']}")

        text_feat_padding = torch.zeros((self.text_feature_max_len, self.text_feature_dim))
        if osp.isfile(iuput_text_feat_path):
            try:
                text_feat = torch.from_numpy(np.load(iuput_text_feat_path))
                text_feat_len = text_feat.shape[1] 
                feat_len = min(self.text_feature_max_len, text_feat_len)
                text_feat_padding[-feat_len:] = text_feat[:feat_len]
            except:
                print('dummy_data: text_feat = torch.from_numpy(np.load(iuput_text_feat_path))')
                output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()
        else:
            print('dummy_data: if osp.isfile(iuput_text_feat_path):')
            print('iuput_text_feat_path: ', iuput_text_feat_path)
            output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()


        if osp.isfile(output_mask_code_path):
            try:
                output_mask_code = torch.from_numpy(np.load(output_mask_code_path)).long()
            except:
                print('dummy_data: output_mask_code = torch.from_numpy(np.load(output_mask_code_path))')
                output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()
        else:
            print('dummy_data: if osp.isfile(output_mask_code_path):')
            print('output_mask_code_path: ', output_mask_code_path)
            output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()
            

        if osp.isfile(iuput_image_code_path):
            try:
                input_image_code = torch.from_numpy(np.load(iuput_image_code_path)).long()
                
                attn_mask = torch.cat([
                    torch.zeros(self.text_feature_max_len - feat_len), 
                    torch.ones(feat_len + self.code_len + 2)
                    ], dim=0)
            except:
                print('dummy_data: input_image_code = Image.open(iuput_image_code_path).convert("RGB")')
                output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()
        else:
            print('dummy_data: if osp.isfile(iuput_image_code_path):')
            print('iuput_image_code_path: ', iuput_image_code_path)
            output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()


        if osp.isfile(output_mask_image_path):
            try:
                output_mask_image = Image.open(output_mask_image_path).convert("L")    
                output_mask_image = to_tensor(output_mask_image)

            except:
                print('dummy_data: output_mask_image = Image.open(output_mask_image_path).convert("L")')
                output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()
        else:
            print('osp.isfile(output_mask_image_path):')
            print('output_mask_image_path: ', input_image_path)
            output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask = self.dummy_data()

        
        return output_mask_code, output_mask_image, input_image_code, text_feat_padding, attn_mask, current_data["dataset"], current_data["mask_name"], current_data["object_name"], torch.tensor(current_data["original_image_size"])


def build_dataset_eval(args, transform, **kwargs):
    return SegmentDataset(args, transform, **kwargs)
