import torch
import numpy as np
# from segment_anything import sam_model_registry, SamPredictor
import os
from tqdm import tqdm
import json
from torchvision.ops import box_convert
import torch
from configs import image_dir, box_json_dir,mask_json_dir, mask_image_dir 
from configs import DEVICE, sam_checkpoint, model_type, Iou_ther
from utils import find_max_iou, load_image, save_annotations_to_json, singleMask2rle, show_mask, show_box
import uuid


# sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
# sam.to(device=DEVICE)  # 定义模型参数
# predictor = SamPredictor(sam)  # 调用预测模型

json_dir = box_json_dir
GT_dir = image_dir


# Create the directories if they don't exist
if not os.path.exists(mask_json_dir):
    os.makedirs(mask_json_dir)
    print(f"Created directory: {mask_json_dir}")

if not os.path.exists(mask_image_dir):
    os.makedirs(mask_image_dir)
    print(f"Created directory: {mask_image_dir}")

    
json_file = os.listdir(json_dir)

for file_name in tqdm(json_file):
    json_path = os.path.join(json_dir, file_name)
    GT_json_path = os.path.join(GT_dir, file_name)
    file_name_image = file_name.replace("json","jpg")
    image_path = os.path.join(image_dir, file_name_image)

    save_mask_json_path = os.path.join(mask_json_dir, file_name)
    save_visual_mask_path = os.path.join(mask_image_dir, file_name_image)
    # if os.path.exists(save_mask_json_path):
    #     continue
    # Open and read the JSON file
    with open(json_path, 'r') as f:
        data = json.load(f)  # Parse the JSON data,annotations[scores,labels,coordinates]
    image = load_image(image_path)
    h, w, _ = image.shape
    # predictor.set_image(image)
    # This variable stores the final figure
    final_image = np.copy(image)  # Start with a copy of the original image

    # Create a figure
    # plt.figure(figsize=(10, 10))
    new_annotations = []
    # Display the image
    # plt.imshow(final_image)
    GT_number = 0
    Inference_num = 0
    for annotations in data["annotations"]:
        coordinates = torch.tensor(annotations["coordinates"])
        label = annotations["label"]

        box = coordinates * torch.Tensor([w, h, w, h])
        input_box = box_convert(boxes=box, in_fmt="cxcywh", out_fmt="xyxy").numpy()
        max_iou, Rle_data_GT,max_iou_index = find_max_iou(input_box, GT_json_path, Iou_ther)
        
        # masks, _, _ = predictor.predict(
        #     point_coords=None,
        #     point_labels=None,
        #     box=input_box[None, :],
        #     multimask_output=False,
        # )
        # mask = masks[0]
        # Rle_data_infer = singleMask2rle(mask)
        # mask = mask_utils.decode(Rle_data_GT)
            
        # # annotations["inference"] = Rle_data_infer
        annotations["GT"] = Rle_data_GT
        annotations["IOU"] = max_iou
        annotations["unique_id"] = str(uuid.uuid4())
        annotations["GT_id"] = int(max_iou_index)
        
        new_annotations.append(annotations)
        
    new_data = {
        "header":data["header"],
        "width":w,
        "Height":h,
        "annotations":new_annotations
    }
    save_annotations_to_json(save_mask_json_path,new_data)
    # # Hide the axes
    # plt.axis('off')
    # plt.savefig(save_visual_mask_path, bbox_inches='tight', pad_inches=0)
