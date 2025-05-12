import os
import os.path as osp
import json
import numpy as np
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from dataset.dataset_utils import text_prompts, crop_image, clean_text, resize_and_pad_image, get_numpy_bounding_box, show_mask, visualize_images, denormalize, train_original_image_path, get_sa_path
# from model.seg_processor import SegProcessor

class TrainSegmentDataset(Dataset):
    def __init__(self, args, processor):
        self.processor = processor
        self.image_size = self.processor.image_processor.image_size

        selected_dataset = args.selected_dataset.split("|")
        print('train_selected_dataset', selected_dataset)
        valid_file_path = []
        for lst_name in sorted(os.listdir(osp.join(args.data_path, "jsonl_train"))):
            if not lst_name.endswith('.jsonl'):
                continue
            if not lst_name[:-6].split('_')[0] in selected_dataset:
                continue
            file_path = os.path.join(args.data_path, "jsonl_train", lst_name)
            valid_file_path.append(file_path)           
        
        print('train_seg_jsonl_file:', sorted([osp.basename(path) for path in valid_file_path]))

        seg_data = []
        for file_path in valid_file_path:
            with open(file_path, 'r') as file:
                current_dataset = osp.basename(file_path)[:-6].split('_')[0]
                if current_dataset == 'sa':
                    sa_dir_num = int(osp.basename(file_path)[:-6].split('_')[-1])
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
                        data_dict["white_pixel_rate"] = data["white_pixel_rate"]
                        data_dict["label_counts"] = data["label_counts"]
                        data_dict["sa_dir_num"] = sa_dir_num

                    seg_data.append(data_dict)

        self.seg_data = seg_data
        self.seg_data_len = len(seg_data)
        self.train_original_image_path = train_original_image_path
        self.output_mask_image_path = osp.join(args.data_path, f"original_mask")
        self.basic_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        self.to_tensor = transforms.ToTensor()

        # self.model_type = 'sft' if args.sft_from_checkpoint != '' else 'pretrain'
        self.model_type = args.model_type

        self.text_prompts = text_prompts
        self.horizontal_flip = transforms.RandomHorizontalFlip(p=1)
        self.random_color_transform = transforms.ColorJitter(brightness=0.2, contrast=0.2, hue=0.05)


    def __getitem__(self, index):
        flag = False
        while flag == False:
            try:
                current_data = self.seg_data[index]
                ds_name = current_data["dataset"]
                
                if ds_name == 'cityscapes':
                    input_image_path = osp.join(self.train_original_image_path[ds_name], current_data['image_id'].split('_')[0], f"{current_data['image_id']}.png")
                elif ds_name == 'sa':
                    sa_path = get_sa_path(current_data['sa_dir_num'], 'image')
                    input_image_path = osp.join(sa_path, f"{current_data['image_id']}.jpg")
                else:
                    input_image_path = osp.join(self.train_original_image_path[ds_name], f"{current_data['image_id']}.jpg")

                if ds_name == 'pc59':
                    output_mask_image_path = osp.join(self.output_mask_image_path, 'pc459', f"{current_data['mask_name']}")
                elif ds_name == 'sa':
                    sa_path = get_sa_path(current_data['sa_dir_num'], 'mask')
                    output_mask_image_path = osp.join(sa_path, f"{current_data['mask_name']}")
                else:
                    output_mask_image_path = osp.join(self.output_mask_image_path, ds_name, f"{current_data['mask_name']}")

                input_image = Image.open(input_image_path).convert("RGB")
                output_mask_image = Image.open(output_mask_image_path).convert("RGB")
                
                flag = True
            
            except Exception as e:
                print(f"Error reading image at index {index}: {e}")
                index = random.choice(self.__len__)  # 随机选择新的索引
                
        # assert np.abs(input_image.size[0] - output_mask_image.size[0]) < 10 and np.abs(input_image.size[1] - output_mask_image.size[1]) < 10
        if input_image.size != output_mask_image.size:
            ori_mask_y, ori_mask_x = output_mask_image.size
            output_mask_image = output_mask_image.resize(input_image.size)
            y, x = input_image.size
            x1, y1, x2, y2 = current_data["mask_bbox"]
            current_data["mask_bbox"] = [x1/ori_mask_x*x, y1/ori_mask_y*y, x2/ori_mask_x*x, y2/ori_mask_y*y]
        
        # input_image_o = input_image
        # output_mask_image_o = output_mask_image

        if ds_name in ["refcoco", "refcocog", "refcoco+", "refclef"] or \
            ds_name == 'sa' and current_data["category"] == "referring":

            if random.random() > 0.5 and self.model_type == 'sft':
                crop_input_image = resize_and_pad_image(input_image, self.image_size)
                crop_output_mask_image = resize_and_pad_image(output_mask_image, self.image_size)
            else:
                crop_input_image = input_image.resize((self.image_size, self.image_size))
                crop_output_mask_image = output_mask_image.resize((self.image_size, self.image_size))
        
            if random.random() > 0.5 or self.model_type == 'sft':
                # print("应用随机颜色变化")
                crop_input_image = self.random_color_transform(crop_input_image)

        else:            
            # image argument
            if ds_name == 'sa' and current_data["white_pixel_rate"] < 0.2 and min(input_image.size) > self.image_size or self.model_type == 'sft' and random.random() > 0.8:
                crop_input_image, crop_output_mask_image = crop_image(current_data["mask_bbox"], input_image, output_mask_image)
            else:
                crop_input_image = input_image.resize((self.image_size, self.image_size))
                crop_output_mask_image = output_mask_image.resize((self.image_size, self.image_size))

            if random.random() > 0.5 and not 'left' in current_data["object_name"] and not 'right' in current_data["object_name"]:
                # print("应用随机水平翻转")
                crop_input_image = self.horizontal_flip(crop_input_image)
                crop_output_mask_image = self.horizontal_flip(crop_output_mask_image)

            if random.random() > 0.5:
                # print("应用随机颜色变化")
                # color_transformed = True
                crop_input_image = self.random_color_transform(crop_input_image)
            # else:
            #     color_transformed = False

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
        pil_images = [crop_input_image]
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


def build_train_dataset(args, processor):
    return TrainSegmentDataset(args, processor)














class TrainVQADataset(Dataset):
    def __init__(self, args, processor, total_num):
        self.processor = processor
        self.image_size = self.processor.image_processor.image_size
        if args.vqa_data_path != '':
            # COCO: 364,100
            with open(args.vqa_data_path) as f:
                datas = json.load(f)
            vqa_data = []
            for data in datas:
                # print(data)
                if 'image' in data and data['image'].split('/')[0] == 'coco':
                    vqa_data.append(data)

            self.vqa_data = vqa_data
            self.vqa_data_len = len(self.vqa_data)
            self.vqa_image_root = train_original_image_path['cocostuff']
            self.total_num = total_num
        else:
            print('No need to use VQA data.')
            self.vqa_data_len = 0
            self.total_num = 0

    def __getitem__(self, index):
        # print('vqa', self.vqa_data_len, index)
        current_data = self.vqa_data[index]
        input_image = Image.open(osp.join(self.vqa_image_root, current_data['id']+'.jpg')).convert('RGB')
        # 随机选择resize还是缩放
        if random.random() > 0.5:
            input_image = input_image.resize((self.image_size, self.image_size))
        else:
            input_image = resize_and_pad_image(input_image, self.image_size, 'RGB')

        janus_conversations = []
        for conv in current_data['conversations']:
            janus_conv = {}
            if conv['from'] == 'human':
                janus_conv['role'] = "<|User|>"
            else:
                janus_conv['role'] = "<|Assistant|>"
            janus_conv['content'] = conv['value'].replace('<image>', self.processor.image_tag)
            # <|Assistant|>: 
            janus_conversations.append(janus_conv)
        # print('janus_conversations', janus_conversations)

        prepare_inputs = self.processor(
            conversations=janus_conversations, images=[input_image], prepare_vqa_data=True, padding_seg_inputs=False,
        )

        return prepare_inputs

    def shuffle(self):
        random.shuffle(self.vqa_data)

    def __len__(self):
        return self.total_num


def build_train_vqa_dataset(args, processor, total_num):
    return TrainVQADataset(args, processor, total_num)
