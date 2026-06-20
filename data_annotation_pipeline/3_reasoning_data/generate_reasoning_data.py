import os
import re
import json
from PIL import Image
import numpy as np
import cv2
from pycocotools import mask as mask_utils
from tqdm import tqdm
import random
import argparse
import torch
from transformers import Qwen2VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from torchvision import transforms
from torchvision.utils import save_image
from datetime import datetime


time_record = datetime.now().strftime("%m%d-%H%M")
SA_DIR_PATTERN = re.compile(r"^sa_\d{6}$")


def is_instance_object(label, instance_dict):
    if label in instance_dict:
        return instance_dict[label]
    return False


kernel = np.ones((10, 10), np.uint8)
def highlight_mask_edge(mask, img, color):
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask_uint8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, contours, -1, color, 3)
    return img


def resize_and_pad_image(original_image, target_size, mode):
    original_width, original_height = original_image.size
    scale_ratio = target_size / max(original_width, original_height)
    scaled_width = int(original_width * scale_ratio)
    scaled_height = int(original_height * scale_ratio)
    scaled_image = original_image.resize((scaled_width, scaled_height))
    black_canvas = Image.new(mode, (target_size, target_size), 'black')
    black_canvas.paste(scaled_image, (0, 0))
    return black_canvas


def generate_data(qwen_model, qwen_processor, image, text, max_new_tokens=32):
    conversation = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {"type": "text", "text": text},
            ],
        }
    ]

    text_prompt = qwen_processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = qwen_processor(
        text=[text_prompt], images=[image], padding=True, return_tensors="pt"
    )
    inputs = inputs.to("cuda")

    output_ids = qwen_model.generate(**inputs, max_new_tokens=max_new_tokens)
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]
    output_text = qwen_processor.batch_decode(
        generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )
    return output_text[0]


def decode_rle(rle_data):
    return mask_utils.decode(rle_data)


def process_json(image_root_path, json_path, data_root_path, qwen_model, qwen_processor, instance_dict):
    parent_dir = os.path.dirname(json_path)
    if "final_ref_json_add_label_counts" in parent_dir:
        parent_dir = os.path.dirname(parent_dir)
    sa_dir = os.path.basename(parent_dir)

    if not SA_DIR_PATTERN.match(sa_dir):
        print(f"Skipping invalid directory: {sa_dir}")
        return

    json_filename = os.path.basename(json_path)
    jpg_filename = os.path.splitext(json_filename)[0]  # remove .json
    jpg_path = os.path.join(image_root_path, sa_dir, f"{jpg_filename}.jpg")

    output_path = os.path.join(data_root_path, sa_dir, 'reasoning_data', json_filename)
    if os.path.exists(output_path):
        return

    self_val_num = 0
    cross_val_num = 0

    if not os.path.exists(jpg_path):
        print(f"Warning: Missing image {jpg_path}")
        return

    image_pil = Image.open(jpg_path).convert("RGB")
    image_pil = resize_and_pad_image(image_pil, 512, "RGB")

    with open(json_path, "r") as f:
        data = json.load(f)

    unique_labels = {ann["label"].lower(): is_instance_object(ann["label"].lower(), instance_dict) for ann in data["annotations"]}

    for ann in data["annotations"]:
        label_key = ann["label"].lower()
        ann["is_instance"] = unique_labels[label_key]
        if not unique_labels[label_key] or data["label_counts"].get(ann["label"], 0) > 1:
            ann["reason_desc"] = ""
            continue

        mask_np = decode_rle(ann["GT"])
        mask_pil = Image.fromarray((mask_np*255).astype(np.uint8), mode='L')
        mask_pil = resize_and_pad_image(mask_pil, 512, "L")
        image_add_mask = highlight_mask_edge(np.array(mask_pil), np.array(image_pil), (0, 255, 0))
        image_add_mask_valid = highlight_mask_edge(np.array(mask_pil), np.array(image_pil), (255, 128, 0))
        image_add_mask_pil = Image.fromarray(image_add_mask)
        image_add_mask_valid_pil = Image.fromarray(image_add_mask_valid)

        prompt = f"""**Task**: Generate unique reasoning expressions for the **{ann["label"]}** highlighted with green edges. Follow this decision hierarchy:  
1. **Internal Reasoning Protocol**
- Determine what the object is based on its function or commonsense knowledge, but do **not** name or mention it.

2. **Object Identification Protocol**
- **Must reference the green-edged target** (failure will invalidate output)
- **Understand green edges are temporary markers for your attention guidance** (Never describe the green edges as object attributes)
- **Do not references textual content on objects** (e.g. text/number on clothing/signs, trademarks or company name)

3. **Output Format**
- Strict template:
```
Highlighted in green: [reasoning description]
```
- Examples revised:
✓ Highlighted in green: the furniture that can both sit and lie down
✓ Highlighted in green: the electrical appliances used for heating food
"""

        reason_desc = generate_data(qwen_model, qwen_processor, image_add_mask_pil, prompt).replace("Highlighted in green: ", "")
        if reason_desc and reason_desc[-1] == ".":
            reason_desc = reason_desc[:-1]
        ann["reason_desc"] = reason_desc

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)


def main(args):
    qwen_model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype="auto", device_map="auto"
    )
    qwen_processor = AutoProcessor.from_pretrained(args.model_path)

    with open(os.path.join(args.project_path, '../2_referring_data', 'instance_dict.json'), 'r', encoding='utf-8') as file:
        instance_dict = json.load(file)

    print('Range:', args.sa_start_num, args.sa_end_num)
    count = 0
    sa_dirs = sorted([o for o in os.listdir(args.data_root_path) if SA_DIR_PATTERN.match(o) and int(o[3:]) >= args.sa_start_num and int(o[3:]) <= args.sa_end_num])
    for sa_dir in sa_dirs:           
        os.makedirs(os.path.join(args.data_root_path, sa_dir, 'reasoning_data'), exist_ok=True)
        for filename in tqdm(
                sorted([o for o in os.listdir(os.path.join(args.data_root_path, sa_dir, "label_data")) if o.endswith('.json')]),
                desc=sa_dir, leave=False
            ):
            file_path = os.path.join(args.data_root_path, sa_dir, "label_data", filename)
            if not os.path.exists(os.path.join(args.data_root_path, sa_dir, "reasoning_data", filename)):
                process_json(args.image_root_path, file_path, args.data_root_path, qwen_model, qwen_processor, instance_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root_path", type=str, required=True)
    parser.add_argument("--image_root_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--project_path", type=str, default="./")
    parser.add_argument("--sa_start_num", type=int, required=True)
    parser.add_argument("--sa_end_num", type=int, required=True)
    args = parser.parse_args()
    main(args)
