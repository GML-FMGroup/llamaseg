import os
import json
import cv2
import numpy as np
from PIL import Image
import random
from pycocotools import mask as maskUtils
import random
import argparse


def random_color():
    return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))


def main(args):
    os.makedirs(args.output_path, exist_ok=True)
    count = 0
    threshold = 0.5
    all_json_file = os.listdir(args.label_json_save_path)
    random.shuffle(all_json_file)

    for json_file in all_json_file:
        if json_file.endswith(".json"):
            with open(os.path.join(args.label_json_save_path, json_file), 'r') as f:
                data = json.load(f)
            
            image_name = data['header']['image_name']
            image_path = os.path.join(args.image_path, image_name)
            image = cv2.imread(image_path)
            image_height, image_width, _ = image.shape
            
            new_image = image.copy()
            have_mask = False

            for annotation in data['annotations']:
                coordinates = annotation['coordinates']
                label = annotation['label']
                score = annotation['score']
                iou = annotation['IOU']
                rle_mask = annotation['GT']

                have_mask = True
                mask = maskUtils.decode(rle_mask)
                
                mask_color = random_color()
                mask_image = np.zeros_like(image)
                mask_image[mask == 1] = mask_color
                for c in range(3):
                    new_image[:, :, c] = np.where(mask == 1, 
                                                mask_image[:, :, c] * threshold + image[:, :, c] * (1 - threshold), 
                                                new_image[:, :, c])
                
                x_center, y_center, width, height = coordinates
                x_min = int((x_center - width / 2) * image_width)
                y_min = int((y_center - height / 2) * image_height)
                x_max = int((x_center + width / 2) * image_width)
                y_max = int((y_center + height / 2) * image_height)
                cv2.rectangle(new_image, (x_min, y_min), (x_max, y_max), mask_color, 3)
                
                text = f"{label}-score:{score:.2f}-iou:{iou:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1.5
                font_thickness = 2
                text_size = cv2.getTextSize(text, font, font_scale, font_thickness)[0]
                text_x = x_min
                text_y = y_min + text_size[1]
                
                shadow_offset = 2
                cv2.putText(new_image, text, (text_x + shadow_offset, text_y + shadow_offset), font, font_scale, (0, 0, 0), font_thickness, cv2.LINE_AA)
                cv2.putText(new_image, text, (text_x, text_y), font, font_scale, mask_color, font_thickness, cv2.LINE_AA)
            
            if have_mask:
                cv2.imwrite(os.path.join(args.output_path, image_name), new_image)
                print(image_name)
            
            if count > 100:
                break
            else:
                count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label_json_save_path", type=str, default="label_result/sa_000000")
    parser.add_argument("--image_path", type=str, default="SA_images/sa_000000")
    parser.add_argument("--output_path", type=str, default="./label_results")
    args = parser.parse_args()
    main(args)
