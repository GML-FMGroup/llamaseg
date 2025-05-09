import os
import os.path as osp
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image 
import random
import torchvision.transforms as transforms
from dataset.dataset_utils import text_prompts, crop_image, clean_text, resize_and_pad_image, show_mask, visualize_images, denormalize, train_original_image_path, get_sa_path

class Train_Dataset(Dataset):
    def __init__(self, args):
        # self.args = args
        selected_dataset = args.selected_dataset.split("|")
        print('selected_dataset', selected_dataset)
        valid_file_path = []
        for lst_name in sorted(os.listdir(osp.join(args.data_path, "jsonl_train"))):
            if not lst_name.endswith('.jsonl'):
                continue
            if not lst_name[:-6].split('_')[0] in selected_dataset:
                continue
            file_path = os.path.join(args.data_path, "jsonl_train", lst_name)
            valid_file_path.append(file_path)           
        
        print('train_jsonl_file:', sorted([osp.basename(path) for path in valid_file_path]))

        train_data = []
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                current_dataset = osp.basename(file_path)[:-6].split('_')[0]
                if current_dataset == 'sa':
                    sa_dir_num = int(osp.basename(file_path)[:-6].split('_')[-1])
                for line_idx, line in enumerate(file):
                    data = json.loads(line)
                    if "original_image_size" in data and min(data["original_image_size"]) < args.image_size:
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
                        data_dict["white_pixel_rate"] = data["white_pixel_rate"]
                        data_dict["label_counts"] = data["label_counts"]
                        data_dict["sa_dir_num"] = sa_dir_num

                    train_data.append(data_dict)

        self.train_data = train_data
        self.train_original_image_path = train_original_image_path
        self.output_mask_image_path = osp.join(args.data_path, f"original_mask")
        self.image_size = args.image_size
        self.llama_type = args.llama_type

        self.basic_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        self.to_tensor = transforms.ToTensor()

        self.text_prompts = text_prompts
        self.horizontal_flip = transforms.RandomHorizontalFlip(p=1)
        self.random_color_transform = transforms.ColorJitter(brightness=0.2, contrast=0.2, hue=0.05)


    def __getitem__(self, index):
        current_data = self.train_data[index]
        ds_name = current_data["dataset"]
        if ds_name == 'cityscapes':
            iuput_image_path = osp.join(self.train_original_image_path[ds_name], current_data['image_id'].split('_')[0], f"{current_data['image_id']}.png")
        elif ds_name == 'sa':
            sa_path = get_sa_path(current_data['sa_dir_num'], 'image')
            iuput_image_path = osp.join(sa_path, f"{current_data['image_id']}.jpg")
        else:
            iuput_image_path = osp.join(self.train_original_image_path[ds_name], f"{current_data['image_id']}.jpg")

        if ds_name == 'pc59':
            output_mask_image_path = osp.join(self.output_mask_image_path, 'pc459', f"{current_data['mask_name']}")
        elif ds_name == 'sa':
            sa_path = get_sa_path(current_data['sa_dir_num'], 'mask')
            output_mask_image_path = osp.join(sa_path, f"{current_data['mask_name']}")
        else:
            output_mask_image_path = osp.join(self.output_mask_image_path, ds_name, f"{current_data['mask_name']}")
            
        iuput_image = Image.open(iuput_image_path).convert("RGB")
        output_mask_image = Image.open(output_mask_image_path)
        output_mask_image = output_mask_image.convert("RGB")
        assert np.abs(iuput_image.size[0] / iuput_image.size[1] - output_mask_image.size[0] / output_mask_image.size[1]) < 0.01, f"{osp.basename(iuput_image_path)} {iuput_image.size} {output_mask_image.size}"
        if iuput_image.size != output_mask_image.size:
            iuput_image = iuput_image.resize(output_mask_image.size)
        
        # iuput_image_o = iuput_image
        # output_mask_image_o = output_mask_image

        if ds_name in ["refcoco", "refcocog", "refcoco+", "refclef"] or \
            ds_name == 'sa' and current_data["category"] == "referring":
            if random.random() > 0.5 and self.llama_type == 'sft':
                crop_iuput_image = resize_and_pad_image(iuput_image, self.image_size)
                crop_output_mask_image = resize_and_pad_image(output_mask_image, self.image_size)
            else:
                crop_iuput_image = iuput_image.resize((self.image_size, self.image_size))
                crop_output_mask_image = output_mask_image.resize((self.image_size, self.image_size))
        
            if random.random() > 0.5 or self.llama_type == 'sft':
                # print("应用随机颜色变化")
                crop_iuput_image = self.random_color_transform(crop_iuput_image)
        else:
            # image argument
            if ds_name == 'sa' and current_data["white_pixel_rate"] < 0.2 or self.llama_type == 'sft' and random.random() > 0.8:
                crop_iuput_image, crop_output_mask_image = crop_image(current_data["mask_bbox"], iuput_image, output_mask_image, self.image_size)
            else:
                crop_iuput_image = iuput_image.resize((self.image_size, self.image_size))
                crop_output_mask_image = output_mask_image.resize((self.image_size, self.image_size))

            if random.random() > 0.5 and not 'left' in current_data["object_name"] and not 'right' in current_data["object_name"]:
                # print("应用随机水平翻转")
                crop_iuput_image = self.horizontal_flip(crop_iuput_image)
                crop_output_mask_image = self.horizontal_flip(crop_output_mask_image)

            if random.random() > 0.5:
                # print("应用随机颜色变化")
                crop_iuput_image = self.random_color_transform(crop_iuput_image)

        output_mask_image_tensor = self.basic_transform(crop_output_mask_image)
        binary_gt_mask = self.to_tensor(crop_output_mask_image.convert('L')).squeeze(0).float()
        binary_gt_mask[binary_gt_mask <= 0.5] = 0
        binary_gt_mask[binary_gt_mask > 0.5] = 1

        iuput_image_tensor = torch.from_numpy(np.array(crop_iuput_image))

        # process text feature
        if current_data["dataset"] in ["reasonseg"]:
            seg_tag = 2
            if current_data["is_sentence"]:
                text = current_data["is_sentence"] + " output the segmentation mask for it."
            else:
                text = random.choice(self.text_prompts).replace("{object_name}", current_data["object_name"])
        else:
            text = random.choice(self.text_prompts).replace("{object_name}", current_data["object_name"])
        text = clean_text(text, current_data["dataset"])
        valid = 1

        return output_mask_image_tensor, iuput_image_tensor, text, torch.tensor(valid), binary_gt_mask,


    def __len__(self):
        return len(self.train_data)


def build_train_dataset(args):
    return Train_Dataset(args)