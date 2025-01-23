from groundingdino.util.inference import load_model, load_image, predict, annotate
import cv2
import os
from tqdm import tqdm
import re

from configs import mask_json_dir, image_dir, useful_txt, box_image_dir
from configs import BOX_TRESHOLD, TEXT_TRESHOLD
from utils import get_crop_image, write_json
import glob
import json
from PIL import Image
import  numpy as np

model = load_model("GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py", "GroundingDINO/weights/groundingdino_swint_ogc.pth")
json_files = glob.glob(os.path.join(mask_json_dir, "**", "*.json"), recursive=True)

# 读取 JSON 文件
for json_file in tqdm(json_files):
    true_label = []
    with open(json_file, 'r') as file:
        data = json.load(file)
    file_name = os.path.basename(json_file)
    image_path = os.path.join(image_dir, file_name.replace(".json",".jpg"))
    image = Image.open(image_path).convert("RGB")
    image_np = np.array(image)
    labels = get_crop_image(data, image_np)
    annotated_frame, image = load_image("crop_image.jpg")
    save_viusal_path = os.path.join(box_image_dir, file_name.replace(".json",".jpg"))
    
    for lable in labels:
        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=lable,
            box_threshold=BOX_TRESHOLD,
            text_threshold=TEXT_TRESHOLD
        )
        if len(boxes) == 0:
            true_label.append(lable)
        annotated_frame = annotate(image_source=annotated_frame, boxes=boxes, logits=logits, phrases=phrases)#繪畫
            
    text_words = ".".join(true_label)
    input_text = f"{file_name}:{text_words}"
    with open(useful_txt, 'a') as f:
        f.write(input_text + '\n')  # '\n' ensures the text is on a new line
    cv2.imwrite(save_viusal_path, annotated_frame)#繪畫


