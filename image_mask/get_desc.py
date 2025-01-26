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
from utils import highlight_mask_edge,save_annotations_to_json
from configs import des_json_dir, filter_mask_dir, image_dir
from internvl import intervl2_run
import pycocotools.mask as mask_utils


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
        text = """
        **Prompt for Referring Expression Generation with Dual Cues**  

        **Task**: Generate unique referring expressions for the **{label}** highlighted with green edges. Follow this decision hierarchy:  

        1. **Object Identification Protocol**  
        - **Must reference the green-edged target** (failure will invalidate output)  
        - **Understand green edges are temporary markers for your attention guidance** (Never describe the green edges as object attributes)
        - When multiple same-class objects exist:  
        a) **Dual-cue Fusion Principle**  
        - Simultaneously analyze *visual distinctiveness* (size, color, state) and *spatial relationships*  
        - Combine both cues unless one provides unambiguous identification 
        b) **Proximity Handling Protocol**  
        - For clustered same-class objects (e.g., two adjacent dogs):  
        ➤ First compare within-class spatial relationships ("leftmost", "frontmost")  
        ➤ Then relate to nearest distinctive non-class object ("near yellow bowl")  
        ➤ Use compound descriptors: "leftmost dog touching brown fence"  

        2. **Spatial Description Constraints**  
        - **Forbidden Ambiguous Relations**:  
        ✗ Avoid generic positional verbs: "behind another dog"  
        ✗ Prohibit circular references: "next to other dog"  
        - **Mandatory Spatial Specificity**:  
        ✓ Require anchor points: "between labrador and fire hydrant"  
        ✓ Allow clock positions only for radial layouts  

        3. **Visual-Spatial Balancing**  
        - **Visual dominance allowed only when**:  
        ▶ Attribute creates unique identification (e.g., "only spotted dog")  
        ▶ **Spatial cues are applicable to other same-class object**
        - **Spatial priority triggered when**:  
        ▶ Objects share >80% visual attributes  
        ▶ Cluster density exceeds 3 objects/m² (in image space)  

        4. **Output Format**  
        - Strict template:  
        ```
        Highlighted in green: [determiner][visual-spatial fusion descriptor]
        ```
        - Required determiners for ambiguity prevention:  
        "the", "that", "this" when multiple candidates exist  
        - Examples revised:  
        ✓ Highlighted in green: the leftmost dog pressing against fence  
        ✓ Highlighted in green: this golden retriever behind german shepherd  
        ✓ Highlighted in green: that small poodle on blue cushion  
        ✗ Invalid (ambiguous): dog behind another dog  
        """
                # print(label, answer)
        if answer != 'true':
            annotation["des"] = "Bad word"
            continue
        # if len(annotations_dict[label]) > 1:
        #     text = f'''You are asked to generate instruction tuning data for language-guided reasoning instance segmentation. Please observe the object {label} in the red box in the figure and generate a brief description of the appearance and relative position relationship of the object based on its appearance, relative position relationship (or both). Please output the brief description (no more than 10 words) directly. '''
        # #只有一个物体
        # else:
        #     text = f'''You are asked to generate instruction tuning data for language-guided reasoning instance segmentation. Please observe the object {label} in the red box in the figure and generate an appearance short description for this object. The question should try to consider the purpose and nature of the object {label}, not just its appearance. Please output the brief description (no more than 10 words) directly.'''
        mask = mask_utils.decode(annotation["GT"])

        # coordinates = torch.tensor(annotation["coordinates"])

        # box = coordinates * torch.Tensor([w, h, w, h])
        # input_box = box_convert(boxes=box, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        image = highlight_mask_edge(image_path, mask)

        image.thumbnail((1024,1024))
        image_push_path = "1.jpg"
        
        image.save(image_push_path)
        
        des_text = intervl2_run(text, image_push_path)
        annotation["des"] = des_text
        revised_tag = 1
        # print(label, des_text)
        # time.sleep(1)
    if revised_tag == 1:
        save_annotations_to_json(des_json_path,data)