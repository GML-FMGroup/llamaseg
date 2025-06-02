import os
import argparse

# Get the current working directory
current_dir = os.getcwd()
parser = argparse.ArgumentParser(description="Script for processing data")

# Add an argument for Data_number
parser.add_argument(
    "--data_number", 
    type=str, 
    default="sa_000221", 
    help="Input the Data_number value (default is 'sa_000000')"
)

# Parse the arguments
args = parser.parse_args()

# Get the Data_number from arguments
Data_number = args.data_number

image_dir = os.path.join("/data/wengtengjin/SA1B_dataset/", Data_number)

current_path = os.path.join(current_dir, Data_number)

if not os.path.exists(current_path):
    os.makedirs(current_path)
    print(f"Created directory: {current_path}")

# #get_words,need to put the lables txt in the same folder
words_txt = os.path.join(current_path, Data_number + ".txt")
# model_dir = "Qwen/Qwen2-VL-2B-Instruct"

#get_boxes
box_json_dir = os.path.join(current_path, "box_json")
box_image_dir = box_json_dir.replace("box_json", "box_image")

BOX_TRESHOLD = 0.2
TEXT_TRESHOLD = 0.2

#get_masks
mask_json_dir = os.path.join(current_path, "mask_json")
mask_image_dir = mask_json_dir.replace("mask_json","mask_image")

Iou_ther = 0.85

