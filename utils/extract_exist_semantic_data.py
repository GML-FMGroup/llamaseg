# Modified from:
#   LISA: https://github.com/dvlab-research/LISA/blob/main/utils/sem_seg_dataset.py
import numpy as np
import json
import os
from PIL import Image
import cv2
import glob
from scipy.ndimage import label as ndlb
import argparse
from tqdm import tqdm


def init_ade20k(base_image_dir):
    with open(os.path.join("utils", "ade20k_classes.json"), "r") as f:
        ade20k_classes = json.load(f)
    ade20k_classes = np.array(ade20k_classes)
    image_ids = sorted(
        os.listdir(os.path.join(base_image_dir, "ade20k", "images", "training"))
    )
    ade20k_image_ids = []
    for x in image_ids:
        if x.endswith(".jpg"):
            ade20k_image_ids.append(x[:-4])
    ade20k_images = []
    for image_id in ade20k_image_ids:
        ade20k_images.append(
            os.path.join(
                base_image_dir,
                "ade20k",
                "images",
                "training",
                "{}.jpg".format(image_id),
            )
        )
    ade20k_labels = [
        x.replace(".jpg", ".png").replace("images", "annotations")
        for x in ade20k_images
    ]
    print("ADE20K: ", len(ade20k_images))
    return ade20k_classes, ade20k_images, ade20k_labels


def init_cocostuff(base_image_dir):
    cocostuff_classes = []
    with open(os.path.join("utils", "cocostuff_classes.txt")) as f:
        for line in f.readlines()[1:]:
            cocostuff_classes.append(line.strip().split(": ")[-1])
    cocostuff_classes = np.array(cocostuff_classes)
    cocostuff_images = []

    cocostuff_labels = glob.glob(
        os.path.join(base_image_dir, "cocostuff", "train2017", "*.png")
    )
    cocostuff_images = [
        x.replace(".png", ".jpg").replace("cocostuff", "coco") for x in cocostuff_labels
    ]

    print("COCO-Stuff: ", len(cocostuff_images))
    return cocostuff_classes, cocostuff_images, cocostuff_labels


def get_numpy_bounding_box(mask):
    indices = np.where(mask > 0)
    if indices[0].shape[0] == 0:
        return [0, 0, 0, 0]
    min_x, min_y = indices[0].min(), indices[1].min()
    max_x, max_y = indices[0].max(), indices[1].max()
    return [int(min_x), int(min_y), int(max_x), int(max_y)]


def extract_data(
    classes_list, images_list, labels_list, train_data_save_path, dataset_name
):
    mask_save_dir = os.path.join(train_data_save_path, "original_mask", dataset_name)
    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(train_data_save_path + "jsonl", exist_ok=True)
    jsonl_path = os.path.join(train_data_save_path, "jsonl", f"{dataset_name}.jsonl")

    if dataset_name == "cocostuff":
        cocostuff_class2index = {
            c: i for i, c in enumerate(classes_list)
        }

    mask_num = 0
    with open(jsonl_path, "w", encoding="utf-8") as outfile:
        for i in tqdm(range(len(labels_list)), desc=f"Processing {dataset_name}"):
            mask_path = labels_list[i]
            image_path = images_list[i]
            bsname = os.path.basename(image_path)[:-4]

            gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if dataset_name == "ade20k":
                gt_mask[gt_mask == 0] = 255
                gt_mask -= 1
                gt_mask[gt_mask == 254] = 255
            elif dataset_name == "cocostuff":
                for c, i in cocostuff_class2index.items():
                    if "-" in c:
                        gt_mask[gt_mask == i] = 255
            else:
                break

            unique_label = np.unique(gt_mask).tolist()
            if 255 in unique_label:
                unique_label.remove(255)
            for gt_id in unique_label:
                mask = np.zeros(gt_mask.shape).astype(np.uint8)
                mask[gt_mask == gt_id] = 255
                mask_image = Image.fromarray(mask, mode='L')
                name = classes_list[gt_id]

                origin_size_white_pixel = int(mask.sum() / 255)
                if origin_size_white_pixel == 0:
                    continue

                white_pixel_rate = round(origin_size_white_pixel/mask_image.size[0]/mask_image.size[1], 5)
                labeled_mask, _ = ndlb(mask)
                connected_regions = len(np.unique(labeled_mask)) - 1
                if connected_regions == 0:
                    connected_regions = 1
                if white_pixel_rate < 0.001 or white_pixel_rate / connected_regions < 0.001:
                    continue

                mask_save_path = os.path.join(mask_save_dir, f"{bsname}_{name.replace(' ', '_')}.png")
                mask_image.save(mask_save_path)

                outfile.write(json.dumps({
                    "image_id": bsname,
                    "mask_id": f"{mask_num}",
                    "mask_name": f"{bsname}_{name.replace(' ', '_')}.png",
                    "original_image_size": mask_image.size, 
                    "origin_size_white_pixel": origin_size_white_pixel,
                    "white_pixel_rate": white_pixel_rate,
                    "connected_regions": connected_regions,
                    "object_name": name,
                    "mask_bbox": get_numpy_bounding_box(mask)
                }) + '\n')  
            
                mask_num += 1


def main(args):
    os.makedirs(args.train_data_save_path, exist_ok=True)

    ade20k_classes, ade20k_images, ade20k_labels = init_ade20k(args.exist_data_path)
    extract_data(ade20k_classes, ade20k_images, ade20k_labels, args.train_data_save_path, "ade20k")

    cocostuff_classes, cocostuff_images, cocostuff_labels = init_cocostuff(args.exist_data_path)
    extract_data(cocostuff_classes, cocostuff_images, cocostuff_labels, args.train_data_save_path, "cocostuff")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exist_data_path", type=str, required=True, help="Path to the exist segmentation data directory")
    parser.add_argument("--train_data_save_path", type=str, required=True, help="Path to save the organized training data")
    args = parser.parse_args()
    main(args)



