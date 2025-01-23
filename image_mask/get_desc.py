import os
# import numpy as np
# import matplotlib.pyplot as plt
# from pycocotools import mask as maskUtils
import glob
from tqdm import tqdm
import json
import time
# import shutil
# from PIL import Image
from collections import defaultdict
import random
from torchvision.ops import box_convert
import torch
from utils import draw_boxes_on_image,save_annotations_to_json
from configs import des_json_dir, filter_mask_dir, image_dir
from internvl import intervl2_run


# Create the directories if they don't exist
if not os.path.exists(des_json_dir):
    os.makedirs(des_json_dir)
    print(f"Created directory: {des_json_dir}")
    
json_files = glob.glob(os.path.join(filter_mask_dir, "**", "*.json"), recursive=True)
random.shuffle(json_files)
# 读取 JSON 文件
for json_file in tqdm(json_files):
    with open(json_file, 'r') as file:
        data = json.load(file)
        
    file_name = os.path.basename(json_file)
    image_path = os.path.join(image_dir, file_name.replace(".json",".jpg"))
    des_json_path = os.path.join(des_json_dir, file_name)
    h, w = data["Height"], data["width"]
    if os.path.exists(des_json_path):
        continue
    
    # image = Image.open(image_path).convert("RGB")
    
    # 创建一个 defaultdict，默认值为列表,统计一下是否单个
    annotations_dict = defaultdict(list)
    for annotation in data["annotations"]:
        label = annotation["label"]
        coordinates = torch.tensor(annotation["coordinates"])

        box = coordinates * torch.Tensor([w, h, w, h])
        input_box = box_convert(boxes=box, in_fmt="cxcywh", out_fmt="xyxy").numpy()
        annotations_dict[label].append(input_box)
    revised_tag = 0

    for annotation in data["annotations"]:
        label = annotation["label"]
                #先判断是否是实例
        judge_text = f"Given a label '{label}', if the label corresponds to an instance of an object (such as 'person', 'dog', or 'cat'), output true. If the label refers to an amorphous, uncountable object with no fixed shape (such as 'sky', 'grass', or 'water'), return false."
        # print(judge_text)
        answer = intervl2_run(judge_text).lower()
        # print(label, answer)
        if answer != 'true':
            annotation["des"] = "Bad word"

            continue
        if len(annotations_dict[label]) > 1:
            text = f'''You are asked to generate instruction tuning data for language-guided reasoning instance segmentation. Please observe the object {label} in the red box in the figure and generate a brief description of the appearance and relative position relationship of the object based on its appearance, relative position relationship (or both). Please output the brief description (no more than 10 words) directly. '''
        #只有一个物体
        else:
            text = f'''You are asked to generate instruction tuning data for language-guided reasoning instance segmentation. Please observe the object {label} in the red box in the figure and generate an appearance short description for this object. The question should try to consider the purpose and nature of the object {label}, not just its appearance. Please output the brief description (no more than 10 words) directly.'''

        coordinates = torch.tensor(annotation["coordinates"])

        box = coordinates * torch.Tensor([w, h, w, h])
        input_box = box_convert(boxes=box, in_fmt="cxcywh", out_fmt="xyxy").numpy()
        image = draw_boxes_on_image(image_path, input_box)
        image.thumbnail((512,512))
        image_push_path = "1.jpg"
        
        image.save(image_push_path)
        
        des_text = intervl2_run(text, image_push_path)
        annotation["des"] = des_text
        revised_tag = 1
        # print(label, des_text)
        # time.sleep(1)
    if revised_tag == 1:
        save_annotations_to_json(des_json_path,data)