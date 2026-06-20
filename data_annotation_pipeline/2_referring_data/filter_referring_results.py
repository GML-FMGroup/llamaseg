import os
import json
from collections import defaultdict
from tqdm import tqdm
import argparse


def main(args):
    for sa_folder in sorted(os.listdir(args.data_root_path)):
        if not sa_folder.startswith('sa_00') or int(sa_folder[3:]) < args.sa_start_num or int(sa_folder[3:]) > args.sa_end_num:
            continue
        
        preliminary_ref_json_path = os.path.join(args.data_root_path, sa_folder, 'preliminary_ref_result')
        referring_data_json_path = os.path.join(args.data_root_path, sa_folder, 'referring_data')
        os.makedirs(referring_data_json_path, exist_ok=True)
        
        for json_file in tqdm(os.listdir(preliminary_ref_json_path), desc=sa_folder, leave=False):
            if not json_file.endswith('.json'):
                continue
            json_path = os.path.join(preliminary_ref_json_path, json_file)
            
            with open(json_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            annotations = data.get('annotations', [])
            for annotation in annotations:
                if 'ref_desc' not in annotation:
                    annotation['ref_desc'] = ''
            
            label_dict = defaultdict(list)
            for annotation in annotations:
                if annotation['is_instance'] and annotation['ref_desc']:
                    label_dict[annotation['label']].append(annotation)
            
            filtered_annotations = []
            for label, group in label_dict.items():
                ref_desc_count = defaultdict(int)
                for item in group:
                    ref_desc_count[item['ref_desc']] += 1
                
                for item in group:
                    if ref_desc_count[item['ref_desc']] > 1:
                        item['false_ref_desc'] = item['ref_desc']
                        item['ref_desc'] = ''
                        print(sa_folder, json_file, label, item['ref_desc'])
                    filtered_annotations.append(item)

            for original_ann in data['annotations']:
                for filtered_ann in filtered_annotations:
                    if original_ann['unique_id'] == filtered_ann['unique_id'] and original_ann['ref_desc'] != filtered_ann['ref_desc']:
                        original_ann.update(filtered_ann)
            
            output_json_path = os.path.join(referring_data_json_path, json_file)
            with open(output_json_path, 'w', encoding='utf-8') as file:
                json.dump(data, file, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root_path", type=str, required=True)
    parser.add_argument("--sa_start_num", type=int, default=0)
    parser.add_argument("--sa_end_num", type=int, default=20)
    args = parser.parse_args()
    main(args)




