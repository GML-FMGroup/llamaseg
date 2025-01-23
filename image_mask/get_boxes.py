from groundingdino.util.inference import load_model, load_image, predict, annotate
import cv2
import os
from tqdm import tqdm
import re

from configs import prompt_txt, box_json_dir, box_image_dir, image_dir
from configs import BOX_TRESHOLD, TEXT_TRESHOLD
from utils import write_json


model = load_model("GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py", "GroundingDINO/weights/groundingdino_swint_ogc.pth")


# Create the directories if they don't exist
if not os.path.exists(box_image_dir):
    os.makedirs(box_image_dir)
    print(f"Created directory: {box_image_dir}")

if not os.path.exists(box_json_dir):
    os.makedirs(box_json_dir)
    print(f"Created directory: {box_json_dir}")

prompts_list = []
# Open the file and process each line
with open(prompt_txt, 'r') as file:
    for line in file:
        line = line.strip()  # Remove leading/trailing whitespace
        prompts_list.append(line)



for file_prompt in tqdm(prompts_list):
    if ":" not in file_prompt:
        continue
    file_name = file_prompt.split(":")[0]
    image_path = os.path.join(image_dir, file_name)
    save_viusal_path = os.path.join(box_image_dir, file_name)
    save_json_path = os.path.join(box_json_dir, file_name[0:-3] + "json")
    if os.path.exists(save_json_path):
        continue
    try:
        prompt = file_prompt.split(":")[1]
    except:
        print(f"{file_name} have bo words")
        continue

    if len(prompt) > 100:
        print(f"{file_name} error words")
        continue
    try:
        annotated_frame, image = load_image(image_path)
    except:
        continue
    
        
    prompt_list = prompt.split(".")
    #make sure five different words
    prompt_list = list(set(prompt_list))
    max_length = min(len(prompt_list), 5)
    prompt_list = prompt_list[:max_length]
    
    boxes_list = []
    logits_list = []
    phrases_list = []

    for prompt in prompt_list:
        prompt = prompt.lower()

        boxes, logits, phrases = predict(
            model=model,
            image=image,
            caption=prompt,
            box_threshold=BOX_TRESHOLD,
            text_threshold=TEXT_TRESHOLD
        )
        # if len(boxes) > 3:    #box太多就不要了
        #     continue
        # annotated_frame = annotate(image_source=annotated_frame, boxes=boxes, logits=logits, phrases=phrases)#繪畫

        for box in boxes:
            boxes_list.append(box.tolist())
        for logit in logits:
            logits_list.append(logit.tolist())
        for phrase in phrases:
            phrases_list.append(phrase)

    if len(boxes_list) ==0:
        continue
    write_json(boxes_list, logits_list, phrases_list, save_json_path, file_name)
    # cv2.imwrite(save_viusal_path, annotated_frame)#繪畫

