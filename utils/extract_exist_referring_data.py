# Modified from:
#   LISA: https://github.com/dvlab-research/LISA/blob/main/utils/refer_seg_dataset.py
import numpy as np
import json
import os
from PIL import Image
import cv2
import glob
from scipy.ndimage import label as ndlb
import argparse
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools import mask as pycoco_get_mask
from grefer import G_REFER
from refer import REFER


def init_ref(base_image_dir, dataset_name):
    base_image_dir = os.path.join(base_image_dir, "refer_seg")
    if dataset_name == "refcocog":
        splitBy = "umd"
    else:
        splitBy = "unc"

    if dataset_name == "grefcoco":
        refer_api = G_REFER(base_image_dir, dataset_name, splitBy)
    else:
        refer_api = REFER(base_image_dir, dataset_name, splitBy)
    ref_ids_train = refer_api.getRefIds(split="train")
    images_ids_train = refer_api.getImgIds(ref_ids=ref_ids_train)
    refs_train = refer_api.loadRefs(ref_ids=ref_ids_train)

    loaded_images = refer_api.loadImgs(image_ids=images_ids_train)
    images_list = []

    for item in loaded_images:
        item = item.copy()
        if dataset_name == "refclef":
            item["file_name"] = os.path.join(
                base_image_dir, "images/saiapr_tc-12", item["file_name"]
            )
        else:
            item["file_name"] = os.path.join(
                base_image_dir, "images/mscoco/images/train2014", item["file_name"]
            )
        images_list.append(item)

    annotations = refer_api.Anns

    img2refs = {}
    for ref in refs_train:
        image_id = ref["image_id"]
        if image_id not in img2refs:
            img2refs[image_id] = []
        img2refs[image_id].append(ref)

    print(
        "dataset {} (refs {}) (train split) has {} images and {} annotations.".format(
            dataset_name,
            splitBy,
            len(images_list),
            len(annotations)
        )
    )

    return images_list, annotations, img2refs


def extract_masks_from_image(refs, image_info, annotations):
    sents = []
    ann_ids = []
    for ref in refs:
        for sent in ref["sentences"]:
            text = sent["sent"]
            sents.append(text)
            ann_ids.append(ref["ann_id"])

    flag = False
    masks = []
    for ann_id in ann_ids:
        if isinstance(ann_id, list):
            flag = True
            if -1 in ann_id:
                assert len(ann_id) == 1
                m = np.zeros((image_info["height"], image_info["width"])).astype(
                    np.uint8
                )
            else:
                m_final = np.zeros(
                    (image_info["height"], image_info["width"])
                ).astype(np.uint8)
                for ann_id_i in ann_id:
                    ann = annotations[ann_id_i]

                    if len(ann["segmentation"]) == 0:
                        m = np.zeros(
                            (image_info["height"], image_info["width"])
                        ).astype(np.uint8)
                    else:
                        if type(ann["segmentation"][0]) == list:  # polygon
                            rle = pycoco_get_mask.frPyObjects(
                                ann["segmentation"],
                                image_info["height"],
                                image_info["width"],
                            )
                        else:
                            rle = ann["segmentation"]
                            for i in range(len(rle)):
                                if not isinstance(rle[i]["counts"], bytes):
                                    rle[i]["counts"] = rle[i]["counts"].encode()
                        m = pycoco_get_mask.decode(rle)
                        m = np.sum(
                            m, axis=2
                        )  # sometimes there are multiple binary map (corresponding to multiple segs)
                        m = m.astype(np.uint8)  # convert to np.uint8
                    m_final = m_final | m
                m = m_final
            masks.append(m)
            continue

        ann = annotations[ann_id]

        if len(ann["segmentation"]) == 0:
            m = np.zeros((image_info["height"], image_info["width"])).astype(
                np.uint8
            )
            masks.append(m)
            continue

        if type(ann["segmentation"][0]) == list:  # polygon
            rle = pycoco_get_mask.frPyObjects(
                ann["segmentation"], image_info["height"], image_info["width"]
            )
        else:
            rle = ann["segmentation"]
            for i in range(len(rle)):
                if not isinstance(rle[i]["counts"], bytes):
                    rle[i]["counts"] = rle[i]["counts"].encode()
        m = pycoco_get_mask.decode(rle)
        m = np.sum(
            m, axis=2
        )  # sometimes there are multiple binary map (corresponding to multiple segs)
        m = m.astype(np.uint8)  # convert to np.uint8
        masks.append(m)

    return sents, masks


def get_numpy_bounding_box(mask):
    indices = np.where(mask > 0)
    if indices[0].shape[0] == 0:
        return [0, 0, 0, 0]
    min_x, min_y = indices[0].min(), indices[1].min()
    max_x, max_y = indices[0].max(), indices[1].max()
    return [int(min_x), int(min_y), int(max_x), int(max_y)]


def extract_data(
    images_list, 
    annotations,
    img2refs,
    dataset_name, 
    train_data_save_path
):
    mask_save_dir = os.path.join(train_data_save_path, "original_mask", dataset_name)
    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(train_data_save_path + "jsonl", exist_ok=True)
    jsonl_path = os.path.join(train_data_save_path, "jsonl", f"{dataset_name}.jsonl")

    mask_num = 0
    with open(jsonl_path, "w", encoding="utf-8") as outfile:
        for i in tqdm(range(len(images_list)), desc=f"Processing {dataset_name}"):
            image_info = images_list[i]
            image_path = image_info["file_name"]
            image_basename_without_jpg = os.path.basename(image_path)[:-4]
            image_id = image_info["id"]
            refs = img2refs[image_id]
            if len(refs) == 0:
                continue

            sents, masks = extract_masks_from_image(refs, image_info, annotations)
            for object_name, mask in zip(sents, masks):
                object_name_filtered = object_name.replace("/", "").replace(" ", "").replace("$", "")
                mask_save_path = os.path.join(mask_save_dir, f"{image_basename_without_jpg}_{object_name_filtered}.png")
                mask_image = Image.fromarray((mask*255).astype(np.uint8), mode='L')
                mask_image.save(mask_save_path)
                
                origin_size_white_pixel = int(mask.sum() / 255)
                if origin_size_white_pixel == 0:
                    continue
                white_pixel_rate = round(origin_size_white_pixel/mask_image.size[0]/mask_image.size[1], 5)
                labeled_mask, _ = ndlb(mask)
                connected_regions = len(np.unique(labeled_mask)) - 1
                if connected_regions == 0:
                    connected_regions = 1

                outfile.write(json.dumps({
                    "image_id": image_id,
                    "mask_id": f"{mask_num}",
                    "mask_name": f"{image_basename_without_jpg}_{object_name_filtered}.png",
                    "original_image_size": mask_image.size, 
                    "origin_size_white_pixel": origin_size_white_pixel,
                    "white_pixel_rate": white_pixel_rate,
                    "connected_regions": connected_regions,
                    "object_name": object_name,
                    "mask_bbox": get_numpy_bounding_box(mask)
                }) + '\n')  
            
                mask_num += 1


def main(args):
    os.makedirs(args.train_data_save_path, exist_ok=True)
    for dataset_name in ["refcoco", "refcoco+", "refcocog", "refclef"]:
        images_list, annotations, img2refs = init_ref(args.exist_data_path, dataset_name)
        extract_data(
            images_list, 
            annotations, 
            img2refs, 
            dataset_name, 
            args.train_data_save_path
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exist_data_path", type=str, required=True, help="Path to the exist segmentation data directory")
    parser.add_argument("--train_data_save_path", type=str, required=True, help="Path to save the organized training data")
    args = parser.parse_args()
    main(args)
