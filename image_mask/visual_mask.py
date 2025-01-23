import os
import numpy as np
import matplotlib.pyplot as plt
from pycocotools import mask as maskUtils
import glob
from tqdm import tqdm
import json
import shutil
from PIL import Image
from configs import mask_json_dir
# from utils import is_disconnected

save_dir = mask_json_dir.replace("mask_json", "visual_mask")

# 每次运行清空
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
os.makedirs(save_dir)

json_files = glob.glob(os.path.join(mask_json_dir, "**", "*.json"), recursive=True)

# 固定的灰度值
gray_values = [50,150,200,255,30,100,130,170,230]


# 读取 JSON 文件
for json_file in tqdm(json_files):
    with open(json_file, 'r') as file:
        data = json.load(file)

    file_name = os.path.basename(json_file).replace(".json", "")  # 获取文件名，去掉扩展名

    height, width = data["Height"], data["width"]

    combined_image = np.zeros((height, width), dtype=np.uint8)  # 单通道图像

    # 用来记录每个 class_name 的灰度值（确保每个 class_name 只出现一次）
    class_name_values = []
    # 为每个 class_name 分配一个固定的灰度值
    
    class_to_gray = {}
    index = 0
    GT_or_not = 0
    infer_list = []
    for annotation in data["annotations"]:
        if annotation["IOU"] < 0.8:
            infer_list.append(annotation["label"])
    infer_list.append("building")
    infer_list.append("tree")
    
    for annotation in data["annotations"]:
        
        if annotation["label"] in infer_list:
            continue
        #inference or GT
        if annotation["IOU"] >= 0.8:
            segmentation = annotation["GT"]
            GT_or_not = 1
        else:
            segmentation = annotation["inference"]
            continue

        size = segmentation["size"]
        counts = segmentation["counts"]
        class_name = annotation["label"]
        
        # 创建一个 RLE 格式的 mask
        rle_data = {
            'size': size,
            'counts': counts
        }
        mask = maskUtils.decode(rle_data)
        # if not is_disconnected(mask = mask, GT_or_not = GT_or_not, area_threshold=3) and GT_or_not == 0:
        #     continue
            
        
        # 如果 class_name 没有映射到灰度值，则分配一个固定的灰度值
        if class_name not in class_to_gray:
            # 从灰度值列表中分配一个值
            class_to_gray[class_name] = gray_values[index]
            index += 1
        
        # 获取该类名的固定灰度值
        gray_value = class_to_gray[class_name]
        
        # 将该 class_name 和灰度值添加到文件名部分（避免重复添加）
        if f"{class_name}_{gray_value}" not in class_name_values:
            class_name_values.append(f"{class_name}_{gray_value}")
        
        # 将 mask 应用到图像上，mask 为 1 的地方应用灰度值
        combined_image = np.where(mask == 1, gray_value, combined_image)
    if GT_or_not == 0:
        continue
    # 构建文件名，包含所有 class_name 和对应的灰度值
    class_name_str = "_".join(class_name_values)
    save_path = os.path.join(save_dir, f"{file_name}_{class_name_str}.png")
    
    # 将图像转换为 uint8 类型，确保保存时保持原始灰度值
    combined_image = combined_image.astype(np.uint8)

    # 使用 PIL 保存图像，避免颜色映射和归一化
    Image.fromarray(combined_image).save(save_path)

    

