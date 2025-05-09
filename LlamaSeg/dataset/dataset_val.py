import os
import os.path as osp
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image 
import random
import cv2
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from scipy.ndimage import label as ndlb
import re
from dataset.dataset_utils import text_prompts, crop_image, clean_text, resize_and_pad_image, get_numpy_bounding_box, show_mask, visualize_images, denormalize, val_original_image_path, get_sa_path


class Val_Dataset(Dataset):
    def __init__(self, args):
        selected_dataset = args.selected_dataset.split("|")
        valid_file_path = []
        for lst_name in sorted(os.listdir(osp.join(args.val_data_path, "jsonl"))):
            if not lst_name.endswith('.jsonl') or not lst_name[:-6] in selected_dataset:
                continue
            file_path = os.path.join(args.val_data_path, "jsonl", lst_name)
            valid_file_path.append(file_path)           
        
        print('val_jsonl_file:', sorted([osp.basename(path) for path in valid_file_path]))

        val_data = []
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                current_dataset = osp.basename(file_path)[:-6]
                for line_idx, line in enumerate(file):
                    data = json.loads(line)
                    # if "original_image_size" in data and min(data["original_image_size"]) < args.image_size:
                    #     continue
                    data_dict = {
                            "image_id": data["image_id"], # 000000455401
                            "object_name": data["object_name"],
                            "mask_name": data["mask_name"], # ADE_val_00000501_step.png
                            # "mask_bbox": data["mask_bbox"],
                            "dataset": current_dataset.split('_')[0], 
                            "full_val_dataset_name": current_dataset, 
                        }
                    if current_dataset in ["reasonseg"]:
                        data_dict["is_sentence"] = data["is_sentence"]
                    # elif current_dataset in ["sa"]:
                    #     data_dict["category"] = data["category"]
                    #     data_dict["label"] = data["label"]
                    #     data_dict["label_counts"] = data["label_counts"]

                    val_data.append(data_dict)

        self.val_data = val_data
        self.val_original_image_path = val_original_image_path

        self.output_mask_image_path = osp.join(args.val_data_path, f"original_mask")
        self.image_size = args.image_size
        
        self.basic_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
            ])        
        self.to_tensor = transforms.ToTensor()

        self.resize_or_pad = args.resize_or_pad
        self.text_prompts = [
                "Segment the {object_name} in the provided image.",
            ]

    def __getitem__(self, index):
        current_data = self.val_data[index]
        ds_name = current_data["dataset"]
        full_ds_name = current_data["full_val_dataset_name"]
        if ds_name == 'cityscapes':
            iuput_image_path = osp.join(self.val_original_image_path[ds_name], current_data['image_id'].split('_')[0], f"{current_data['image_id']}.png")
        else:
            iuput_image_path = osp.join(self.val_original_image_path[ds_name], f"{current_data['image_id']}.jpg")

        if ds_name == 'pc59':
            output_mask_image_path = osp.join(self.output_mask_image_path, 'pc459', f"{current_data['mask_name']}")
        # elif ds_name == 'sa':
        #     output_mask_image_path = osp.join(self.train_original_image_path[ds_name].replace('original_image', 'original_mask'), f"{current_data['mask_name']}")
        else:
            output_mask_image_path = osp.join(self.output_mask_image_path, full_ds_name, f"{current_data['mask_name']}")
            
        iuput_image = Image.open(iuput_image_path).convert("RGB")
        output_mask_image = Image.open(output_mask_image_path)
        output_mask_image = output_mask_image.convert("RGB")

        # assert np.abs(iuput_image.size[0] - output_mask_image.size[0]) < 10 and np.abs(iuput_image.size[1] - output_mask_image.size[1]) < 10, f"{full_ds_name} {osp.basename(iuput_image_path)} {iuput_image.size} {output_mask_image.size}"
        assert np.abs(iuput_image.size[0] / iuput_image.size[1] - output_mask_image.size[0] / output_mask_image.size[1]) < 0.01, f"{full_ds_name} {osp.basename(iuput_image_path)} {iuput_image.size} {output_mask_image.size}"
        # if iuput_image.size != output_mask_image.size:
        #     iuput_image = iuput_image.resize(output_mask_image.size)
        
        iuput_image_o = iuput_image
        output_mask_image_o = output_mask_image
        # h, w
        original_shape = torch.tensor([output_mask_image.size[1], output_mask_image.size[0]])

        if self.resize_or_pad == 'resize':
            iuput_image = iuput_image.resize((self.image_size, self.image_size))
            output_mask_image = output_mask_image.resize((self.image_size, self.image_size))
        else:
            iuput_image = resize_and_pad_image(iuput_image, self.image_size, 'RGB')
            output_mask_image = resize_and_pad_image(output_mask_image, self.image_size, 'RGB')

        output_mask_image_tensor = self.basic_transform(output_mask_image)
        binary_gt_mask = self.to_tensor(output_mask_image.convert('L')).squeeze(0).float()
        binary_gt_mask[binary_gt_mask <= 0.5] = 0
        binary_gt_mask[binary_gt_mask > 0.5] = 1

        iuput_image_tensor = torch.from_numpy(np.array(iuput_image))

        # process text feature
        if current_data["dataset"] in ["reasonseg"]:
            if current_data["is_sentence"]:
                text = current_data["is_sentence"] + " output the segmentation mask for it."
            else:
                text = random.choice(self.text_prompts).replace("{object_name}", current_data["object_name"])
        else:
            text = random.choice(self.text_prompts).replace("{object_name}", current_data["object_name"])
        text = clean_text(text, current_data["dataset"])
        valid = 1

        return output_mask_image_tensor, iuput_image_tensor, text, torch.tensor(valid), binary_gt_mask, original_shape, full_ds_name, current_data["object_name"], osp.basename(iuput_image_path)[:-4]


    def __len__(self):
        return len(self.val_data)


def build_validation_dataset(args):
    return Val_Dataset(args)