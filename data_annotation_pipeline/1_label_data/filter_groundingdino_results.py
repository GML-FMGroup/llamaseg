import os
import json
import shutil
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from pycocotools import mask as maskUtils
from scipy.ndimage import label as ndlb
import argparse


def calculate_iou(box1, box2):
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    xi1 = max(x1 - w1 / 2, x2 - w2 / 2)
    yi1 = max(y1 - h1 / 2, y2 - h2 / 2)
    xi2 = min(x1 + w1 / 2, x2 + w2 / 2)
    yi2 = min(y1 + h1 / 2, y2 + h2 / 2)
    
    inter_w = max(0, xi2 - xi1)
    inter_h = max(0, yi2 - yi1)
    inter_area = inter_w * inter_h
    box1_area = w1 * h1
    box2_area = w2 * h2

    union_area = box1_area + box2_area - inter_area
    iou = inter_area / union_area
    return iou


def are_labels_identical(annotations, label1, label2, iou_threshold=0.95):
    """Determine whether the objects on two labels are completely identical"""
    # Group by labels
    group1 = [ann for ann in annotations if ann['label'] == label1]
    group2 = [ann for ann in annotations if ann['label'] == label2]

    # Match the bounding boxes of group2 with those of group1
    matched = [False] * len(group2)
    
    for i, ann1 in enumerate(group1):
        for j, ann2 in enumerate(group2):
            if not matched[j]:
                iou = calculate_iou(ann1['coordinates'], ann2['coordinates'])
                if iou > iou_threshold:
                    matched[j] = True
                    break
    
    # If all detection boxes match, return True
    return all(matched)


def filter_annotations(annotations):
    # Step 1: Group annotations by label
    label_groups = {}
    for annotation in annotations:
        label = annotation['label']
        if label not in label_groups:
            label_groups[label] = []
        label_groups[label].append(annotation)

    # Filter by connected area and quantity
    filtered_by_ndlb = {}
    for label, group in label_groups.items():
        if len(group) > 4:
            continue
        flag = False
        for ann in group:
            mask = maskUtils.decode(ann['GT'])
            labeled_mask, _ = ndlb(mask)
            remaining_labels = np.unique(labeled_mask)
            if len(remaining_labels) > 4:
                flag = True
                break
        if not flag:
            filtered_by_ndlb[label] = group

    # Step 2: Apply IOU filter to each label group
    filtered_by_iou = []
    for label, group in filtered_by_ndlb.items():
        if len(group) > 1:
            # nesting filter (include relationship)
            exclude_id_group = []
            for i in range(len(group)):
                for j in range(len(group)):
                    if i == j:
                        continue
                    rle_mask2 = group[j]['GT']
                    mask2 = maskUtils.decode(rle_mask2)
                    rle_mask1 = group[i]['GT']
                    mask1 = maskUtils.decode(rle_mask1)
                    inter_area = np.logical_and(mask1, mask2).sum()
                    mask2_area = mask2.sum()
                    mask1_area = mask1.sum()
                    if np.abs(inter_area - mask2_area)/mask2_area < 0.025 and mask2_area < mask1_area:
                        exclude_id_group.append(group[j]['unique_id'])
            filter_nesting_group = []
            for data in group:
                if data['unique_id'] not in exclude_id_group:
                    filter_nesting_group.append(data)
            
            ious = [annotation['IOU'] for annotation in filter_nesting_group]
            scores = [annotation['score'] for annotation in filter_nesting_group]
            if min(scores) < 0.3:
                continue
            if min(ious) < 0.9:
                continue  # Skip all annotations for this label
                    
            filtered_by_iou.extend(filter_nesting_group)

        elif len(group) == 1:
            if group[0]['IOU'] >= 0.85:
                filtered_by_iou.append(group[0])
        else:
            # This case should not happen as len(group) is either 1 or more
            pass


    annotations = filtered_by_iou
    all_labels = []
    labels_num = {}
    labels_mean_score = {}
    for ann in annotations:
        if ann['label'] not in all_labels:
            all_labels.append(ann['label'])
            selected_anns = [a for a in annotations if a['label']==ann['label']]
            labels_num[ann['label']] = len(selected_anns)
            labels_mean_score[ann['label']] = sum([a['score'] for a in selected_anns]) / len(selected_anns)
    
    # Exclude the low score of two identical labels
    exclude_labels = []
    for l1 in range(len(all_labels)-1):
        if all_labels[l1] in exclude_labels:
            continue
        for l2 in range(l1+1, len(all_labels)):
            if all_labels[l2] in exclude_labels or labels_num[all_labels[l1]] != labels_num[all_labels[l2]]:
                continue
            if labels_mean_score[all_labels[l1]] > labels_mean_score[all_labels[l2]]:
                big_num_label = all_labels[l1]
                small_num_label = all_labels[l2]
            else:
                big_num_label = all_labels[l2]
                small_num_label = all_labels[l1]
            
            if are_labels_identical(annotations, big_num_label, small_num_label):
                exclude_labels.append(small_num_label)

    filtered_by_repeated = []
    for ann in annotations:
        if ann['label'] not in exclude_labels:
            filtered_by_repeated.append(ann)

    # Step 3: Group filtered annotations by GT_id
    gt_id_groups = {}
    for annotation in filtered_by_repeated:
        gt_id = annotation['GT_id']
        if gt_id not in gt_id_groups:
            gt_id_groups[gt_id] = []
        gt_id_groups[gt_id].append(annotation)

    # Step 4: Apply score filter to each GT_id group
    final_annotations = []
    for gt_id, group in gt_id_groups.items():
        scores = [annotation['score'] for annotation in group]
        max_score = max(scores)
        max_score_annotation = max(group, key=lambda x: x['score'])

        if len(group) > 1:
            if max_score < 0.8:
                if max_score_annotation['score'] > 0.3:
                    final_annotations.append(max_score_annotation)
            else:
                high_score_annotations = [annotation for annotation in group if annotation['score'] >= 0.8]
                final_annotations.extend(high_score_annotations)
        else:
            # Only one annotation for this GT_id, check if it's valid based on max_score
            if max_score_annotation['score'] > 0.3:  # Since it's the only one, we use the same threshold as before
                final_annotations.append(max_score_annotation)

    return final_annotations


def process_json_files(json_dir, img_base_dir, output_json_dir, train_images_save_path=None):
    if not os.path.exists(output_json_dir):
        os.makedirs(output_json_dir)
    
    for json_file in tqdm(os.listdir(json_dir), desc=os.path.basename(img_base_dir), leave=False):
        if json_file.endswith('.json'):
            json_path = os.path.join(json_dir, json_file)
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            image_name = data['header']['image_name']
            filtered_annotations = filter_annotations(data['annotations'])
            data['annotations'] = filtered_annotations
            if len(filtered_annotations) == 0:
                continue

            label_counts = defaultdict(int)
            for annotation in filtered_annotations:
                label = annotation.get('label')
                if label:
                    label_counts[label] += 1
            data['label_counts'] = dict(label_counts)

            new_json_path = os.path.join(output_json_dir, json_file)
            with open(new_json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=4)
            
            img_path = os.path.join(img_base_dir, image_name)
            if os.path.isfile(img_path) and train_images_save_path is not None:
                os.makedirs(train_images_save_path, exist_ok=True)
                target_img_path = os.path.join(train_images_save_path, image_name)
                if not os.path.exists(target_img_path):
                    shutil.copy(img_path, target_img_path)

    print(f'finished processing {img_base_dir}')


def main(args):
    sa_folders = sorted([f for f in os.listdir(args.data_root_path) if f.startswith('sa_00') and len(f) == 9 and int(f[3:]) >= args.sa_start_num and int(f[3:]) <= args.sa_end_num])

    for sa_folder in tqdm(sa_folders, desc=f"Processing {args.sa_start_num} - {args.sa_end_num} folders"):
        sa_folder_path = os.path.join(args.data_root_path, sa_folder)
        if os.path.isdir(sa_folder_path):
            mask_json_dir = os.path.join(sa_folder_path, 'mask_json')
            if os.path.exists(mask_json_dir) and os.path.isdir(mask_json_dir):
                label_data_path = os.path.join(sa_folder_path, 'label_data')
                sa_1b_folder_path = os.path.join(args.image_root_path, sa_folder)
                process_json_files(mask_json_dir, sa_1b_folder_path, label_data_path, args.train_images_save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root_path", type=str, required=True)
    parser.add_argument("--image_root_path", type=str, required=True)
    parser.add_argument("--train_images_save_path", type=str, required=True)
    parser.add_argument("--sa_start_num", type=int, required=True)
    parser.add_argument("--sa_end_num", type=int, required=True)
    parser.add_argument("--model_path", type=str, default=None, help="Unused; kept for backward-compatible shell scripts.")
    args = parser.parse_args()
    main(args)
