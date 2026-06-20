import os
import json
import shutil
from PIL import Image
import numpy as np
from pycocotools import mask as maskUtils
import multiprocessing
import argparse


def get_numpy_bounding_box(mask):
    indices = np.where(mask > 0)
    if indices[0].shape[0] == 0:
        return [0, 0, 0, 0]
    min_x, min_y = indices[0].min(), indices[1].min()
    max_x, max_y = indices[0].max(), indices[1].max()
    return [int(min_x), int(min_y), int(max_x), int(max_y)]


def extract_data(annotated_data_path, train_data_save_path, subdir):
    print(f"{subdir} start")
    id_num = 0

    with open(os.path.join(train_data_save_path, "jsonl", f"{subdir}.jsonl"), "w") as jsonl_file:
        mask_json_dir = os.path.join(annotated_data_path, subdir)
        if os.path.isdir(mask_json_dir):
            if os.path.isdir(os.path.join(mask_json_dir, "referring_data")):
                mask_json_dir = os.path.join(mask_json_dir, "referring_data")
            elif os.path.isdir(os.path.join(mask_json_dir, "preliminary_ref_result")):
                mask_json_dir = os.path.join(mask_json_dir, "preliminary_ref_result")

            for json_file in os.listdir(mask_json_dir):
                if json_file.endswith(".json"):
                    json_file_path = os.path.join(mask_json_dir, json_file)
                    with open(json_file_path, "r") as f:
                        data = json.load(f)

                    image_name = data["header"]["image_name"]
                    # original_image_path = os.path.join(images_root_path, subdir, image_name)
                    # target_image_path = os.path.join(train_data_save_path, "original_image")
                    # os.makedirs(target_image_path, exist_ok=True)
                    # if os.path.exists(original_image_path):
                    #     shutil.copy(original_image_path, target_image_path)
                    # else:
                    #     print(f"Skip {original_image_path}")
                    #     continue

                    label_counts = data["label_counts"]
                    masks = {}

                    for ann in data["annotations"]:
                        label = ann["label"]
                        if "#" in label:
                            continue

                        rle = ann["GT"]
                        mask = maskUtils.decode(rle)
                        mask = (mask > 0).astype(np.uint8)

                        # referring segmentation data
                        if ann["ref_desc"]:
                            ref_desc = ann["ref_desc"].replace("/", "").replace(".", "")
                            mask_name = ref_desc[:200].replace(" ", "_").replace("\"", "")
                            image_stem = os.path.splitext(image_name)[0]
                            mask_name = f"{image_stem}_{mask_name}.png"

                            Image.fromarray((mask * 255)).save(os.path.join(train_data_save_path, "original_mask", mask_name))

                            white_pixels = np.sum(mask)
                            area = data["width"] * data["Height"]
                            rate = white_pixels / area

                            entry = {
                                "image_id": image_stem,
                                "mask_id": f"{subdir}_{id_num}",
                                "mask_name": mask_name,
                                "original_image_size": [data["width"], data["Height"]],
                                "origin_size_white_pixel": int(white_pixels),
                                "white_pixel_rate": round(rate, 4),
                                "object_name": ref_desc,
                                "mask_bbox": get_numpy_bounding_box(mask),
                                "category": "referring",
                                "label": label,
                                "label_counts": label_counts[label]
                            }
                            jsonl_file.write(json.dumps(entry) + "\n")
                            id_num += 1

                        if label in masks:
                            masks[label] = np.logical_or(masks[label], mask).astype(np.uint8)
                        else:
                            masks[label] = mask

                    # semantic segmentation data
                    for label, merged_mask in masks.items():
                        image_stem = os.path.splitext(image_name)[0]
                        safe_label = label.replace("/", "").replace(".", "").replace(" ", "_").replace("\"", "")
                        mask_name = f"{image_stem}_{safe_label}.png"
                        Image.fromarray((merged_mask * 255)).save(os.path.join(train_data_save_path, "original_mask", mask_name))
                        white_pixels = np.sum(merged_mask)
                        area = data["width"] * data["Height"]
                        rate = white_pixels / area

                        entry = {
                            "image_id": image_stem,
                            "mask_id": f"{subdir}_{id_num}",
                            "mask_name": mask_name,
                            "original_image_size": [data["width"], data["Height"]],
                            "origin_size_white_pixel": int(white_pixels),
                            "white_pixel_rate": round(rate, 4),
                            "object_name": label,
                            "mask_bbox": get_numpy_bounding_box(merged_mask),
                            "category": "word",
                            "label": label,
                            "label_counts": label_counts[label]
                        }
                        jsonl_file.write(json.dumps(entry) + "\n")
                        id_num += 1

    print(f"{subdir} finished")


def main(args):
    all_sa_dir = sorted([o for o in os.listdir(args.annotated_data_path) if o.startswith("sa_") and int(o[3:]) >= args.sa_start_num and int(o[3:]) <= args.sa_end_num])

    # image_folder = os.path.join(args.train_data_save_path, "original_image")
    # os.makedirs(image_folder, exist_ok=True)
    mask_folder = os.path.join(args.train_data_save_path, "original_mask")
    os.makedirs(mask_folder, exist_ok=True)
    jsonl_folder = os.path.join(args.train_data_save_path, "jsonl")
    os.makedirs(jsonl_folder, exist_ok=True)

    processes = []
    for sa_dir in all_sa_dir:
        p = multiprocessing.Process(target=extract_data, args=(
            args.annotated_data_path,
            args.train_data_save_path,
            sa_dir,
            ))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotated_data_path", type=str, required=True, help="Path to the annotated data directory")
    parser.add_argument("--train_data_save_path", type=str, required=True, help="Path to save the organized training data")
    parser.add_argument("--sa_start_num", type=int, required=True, help="Start number for SA folders")
    parser.add_argument("--sa_end_num", type=int, required=True, help="End number for SA folders")
    args = parser.parse_args()
    main(args)
