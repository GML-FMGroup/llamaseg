import os

# Get the current working directory
current_dir = os.getcwd()

image_dir = "/data/wengtengjin/SA1B_dataset/sa_000000"
Data_number = "sa_000000"

current_path = os.path.join(current_dir, Data_number)

if not os.path.exists(current_path):
    os.makedirs(current_path)
    print(f"Created directory: {current_path}")

#get_words
prompt_txt = os.path.join(current_path, "output.txt")

#get_boxes
box_json_dir = os.path.join(current_path, "box_json")
box_image_dir = box_json_dir.replace("box_json", "box_image")

BOX_TRESHOLD = 0.35
TEXT_TRESHOLD = 0.25

#get_masks
mask_json_dir = os.path.join(current_path, "mask_json")
mask_image_dir = mask_json_dir.replace("mask_json","mask_image")

DEVICE = "cuda:0"
sam_checkpoint = "sam_vit_h_4b8939.pth"  # 定义模型路径
model_type = "vit_h"  # 定义模型类型
Iou_ther = 0.85
