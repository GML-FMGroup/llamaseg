import os
import os.path as osp
import json
import numpy as np
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from dataset.dataset_utils import text_prompts, crop_image, clean_text, resize_and_pad_image, get_numpy_bounding_box, show_mask, visualize_images, denormalize, val_original_image_path
# from model.seg_processor import SegProcessor

class TrainValSegmentDataset(Dataset):
    def __init__(self, args, processor):
        self.processor = processor
        self.image_size = self.processor.image_processor.image_size

        selected_dataset = args.selected_dataset.split("|")
        print('val_selected_dataset', selected_dataset)
        valid_file_path = []
        for lst_name in sorted(os.listdir(osp.join(args.val_data_path, "jsonl_mini"))):
            if not lst_name.endswith('.jsonl'):
                continue
            if not lst_name[:-6].split('_')[0] in selected_dataset:
                continue
            file_path = os.path.join(args.val_data_path, "jsonl_mini", lst_name)
            valid_file_path.append(file_path)           
        
        print('val_seg_jsonl_file:', sorted([osp.basename(path) for path in valid_file_path]))

        seg_data = []
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                current_dataset = osp.basename(file_path)[:-6].split('_')[0]
                for line_idx, line in enumerate(file):
                    data = json.loads(line)
                    if "original_image_size" in data and min(data["original_image_size"]) < self.image_size:
                        continue
                    data_dict = {
                            "image_id": data["image_id"], # 000000455401
                            "object_name": data["object_name"],
                            "mask_name": data["mask_name"], # ADE_val_00000501_step.png
                            "mask_bbox": data["mask_bbox"],
                            "dataset": current_dataset
                        }
                    if current_dataset in ["reasonseg"]:
                        data_dict["is_sentence"] = data["is_sentence"]
                    elif current_dataset in ["sa"]:
                        data_dict["category"] = data["category"]
                        data_dict["label"] = data["label"]
                        data_dict["label_counts"] = data["label_counts"]

                    seg_data.append(data_dict)

        self.seg_data = seg_data
        self.seg_data_len = len(seg_data)
        self.val_original_image_path = val_original_image_path
        self.output_mask_image_path = osp.join(args.val_data_path, f"original_mask")
        self.basic_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        self.to_tensor = transforms.ToTensor()

        self.text_prompts = text_prompts
        self.horizontal_flip = transforms.RandomHorizontalFlip(p=1)
        self.random_color_transform = transforms.ColorJitter(brightness=0.2, contrast=0.2, hue=0.05)


    def __getitem__(self, index):
        current_data = self.seg_data[index]
        ds_name = current_data["dataset"]
        if ds_name == 'cityscapes':
            iuput_image_path = osp.join(self.val_original_image_path[ds_name], current_data['image_id'].split('_')[0], f"{current_data['image_id']}.png")
        else:
            iuput_image_path = osp.join(self.val_original_image_path[ds_name], f"{current_data['image_id']}.jpg")

        if ds_name == 'pc59':
            output_mask_image_path = osp.join(self.output_mask_image_path, 'pc459', f"{current_data['mask_name']}")
        elif 'ref' in ds_name:
            output_mask_image_path = osp.join(self.output_mask_image_path, ds_name+'_val', f"{current_data['mask_name']}")
        elif ds_name == 'sa':
            output_mask_image_path = osp.join(self.val_original_image_path[ds_name].replace('original_image', 'original_mask'), f"{current_data['mask_name']}")
        else:
            output_mask_image_path = osp.join(self.output_mask_image_path, ds_name, f"{current_data['mask_name']}")
            
        iuput_image = Image.open(iuput_image_path).convert("RGB")
        output_mask_image = Image.open(output_mask_image_path)
        output_mask_image = output_mask_image.convert("RGB")
        assert np.abs(iuput_image.size[0] - output_mask_image.size[0]) < 10 and np.abs(iuput_image.size[1] - output_mask_image.size[1]) < 10
        if iuput_image.size != output_mask_image.size:
            iuput_image = iuput_image.resize(output_mask_image.size)
        
        # iuput_image_o = iuput_image
        # output_mask_image_o = output_mask_image

        # 随机选择resize还是缩放
        # if random.random() > 0.5:
        if True:
            crop_iuput_image = iuput_image.resize((self.image_size, self.image_size))
            crop_output_mask_image = output_mask_image.resize((self.image_size, self.image_size))
        else:
            crop_iuput_image = resize_and_pad_image(iuput_image, self.image_size, 'RGB')
            crop_output_mask_image = resize_and_pad_image(output_mask_image, self.image_size, 'RGB')

        output_mask_image_tensor = self.basic_transform(crop_output_mask_image)
        binary_gt_mask = self.to_tensor(crop_output_mask_image.convert('L')).squeeze(0).float()
        binary_gt_mask[binary_gt_mask <= 0.5] = 0
        binary_gt_mask[binary_gt_mask > 0.5] = 1

        # process text feature
        if current_data["dataset"] in ["reasonseg"]:
            if current_data["is_sentence"]:
                text = current_data["is_sentence"] + " output the segmentation mask for it."
            else:
                text = random.choice(self.text_prompts).replace("{object_name}", current_data["object_name"])
        else:
            text = random.choice(self.text_prompts).replace("{object_name}", current_data["object_name"])
        text = clean_text(text, ds_name)

        conversation = [
            {
                "role": "<|User|>",
                "content": f"{text}\n{self.processor.image_tag}",
            },
            {"role": "<|Assistant|>", "content": ""},
        ]
        pil_images = [crop_iuput_image]
        prepare_inputs = self.processor(
            conversations=conversation, images=pil_images, prepare_vqa_data=False, padding_seg_inputs=True, add_image_start_tag=True,
        )

        return dict(
            output_mask_image=output_mask_image_tensor, 
            binary_gt_mask=binary_gt_mask, 
            **prepare_inputs
        )


    def __len__(self):
        return self.seg_data_len



def build_train_val_dataset(args, processor):
    return TrainValSegmentDataset(args, processor)
