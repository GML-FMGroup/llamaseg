import os
import numpy as np
import matplotlib.pyplot as plt
from pycocotools import mask as maskUtils
from PIL import Image
import random
import glob
from tqdm import tqdm
import json
import shutil
from utils import draw_class_name, cxcywh_to_xywh
from configs import mask_json_dir, image_dir




save_dir = mask_json_dir.replace("mask_json", "visual_image")

# 每次运行清空
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
os.makedirs(save_dir)
    
json_files = glob.glob(os.path.join(mask_json_dir, "**", "*.json"), recursive=True)

# 读取 JSON 文件
for json_file in tqdm(json_files):
    with open(json_file, 'r') as file:
        data = json.load(file)
    
    file_name = os.path.basename(json_file)
    image_path = os.path.join(image_dir, file_name.replace(".json",".jpg"))
    save_path = os.path.join(save_dir, file_name.replace(".json",".jpg"))
    if os.path.exists(save_path):
        continue
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    drawed_class = []
    color_dict = {}
    position_name = []
    h, w = data["Height"], data["width"]
    GT = 0
    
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
            GT = 1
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
        coordinates = annotation["coordinates"]
        box = cxcywh_to_xywh(coordinates, w, h)


        
        if class_name not in color_dict:
        # 随机生成颜色 (R, G, B)
            
            color_dict[class_name] = [random.randint(100, 200) for _ in range(3)]
        color = color_dict[class_name]
        # 将 mask 应用到原始图像，mask 为 1 的地方使用随机颜色覆盖
        alpha = np.clip(0.75, 0, 1)

            # 遍历 RGB 通道，应用颜色和透明度
        for c in range(3):  # 对 RGB 三个通道分别处理
            image_np[:, :, c] = np.where(
                mask == 1,
                (1 - alpha) * image_np[:, :, c] + alpha * color[c],
                image_np[:, :, c]
            )
        # if class_name not in drawed_class:
        #     x, y, w, h = box  # bbox 格式为 [XMIN, YMIN, WIDTH, HEIGHT]
        #     text_position = (x, y)
        #     position_name.append([text_position, class_name])
        #     drawed_class.append(class_name)
    if GT == 0:
        continue
    image_np = draw_class_name(position_name, image_np)
    result_image = Image.fromarray(image_np.astype(np.uint8))
    result_image.save(save_path)
    # break