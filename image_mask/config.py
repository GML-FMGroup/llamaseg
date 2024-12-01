import os

# Get the current working directory
current_dir = os.getcwd()

Data_number = "sa_000006"

image_dir = os.path.join("/data/wengtengjin/SA1B_dataset/", Data_number)

current_path = os.path.join(current_dir, Data_number)

if not os.path.exists(current_path):
    os.makedirs(current_path)
    print(f"Created directory: {current_path}")

#get_words
prompt_txt = os.path.join(current_path, "output.txt")
model_dir = "/data/wengtengjin/models/Qwen2-VL-72B-Instruct-GPTQ-Int4"

#get_boxes
box_json_dir = os.path.join(current_path, "box_json")
box_image_dir = box_json_dir.replace("box_json", "box_image")

BOX_TRESHOLD = 0.2
TEXT_TRESHOLD = 0.2

#get_masks
mask_json_dir = os.path.join(current_path, "mask_json")
mask_image_dir = mask_json_dir.replace("mask_json","mask_image")

DEVICE = "cuda:0"
sam_checkpoint = "sam_vit_h_4b8939.pth"  # 定义模型路径
model_type = "vit_h"  # 定义模型类型
Iou_ther = 0.85

#refine json
useful_txt = os.path.join(current_path, "useful.txt")