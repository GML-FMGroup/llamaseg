import os
import json
import random

def process_jsonl_files(input_folder, output_folder):
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    extract_prob = {
        "sky": 0.10,
        "water": 0.10,
        "person": 0.20,
        "building": 0.20,
        "sign": 0.50
    }

    # extract_min_area_rate = 0.005
    extract_min_area_rate_muitl_regions = 0.003
    # extract_max_connected_regions = 5
    
    # 遍历输入文件夹下的所有文件
    for filename in os.listdir(input_folder):
        # 检查文件名是否包含特定字符（提取某个数据集时用到）
        if "ade" in filename and filename.endswith(".jsonl"):
            dataset_name = filename.split('_')[0]
            print(dataset_name)
            input_file_path = os.path.join(input_folder, filename)
            output_file_path = os.path.join(output_folder, filename)
            
            with open(input_file_path, 'r', encoding='utf-8') as infile, \
                 open(output_file_path, 'w', encoding='utf-8') as outfile:
                
                print(output_file_path)
                # 逐行读取JSONL数据
                for line in infile:
                    data = json.loads(line.strip())
                    if 'connected_regions' not in data or data['connected_regions'] == 0:
                        data['connected_regions'] = 1
                    # 检查white_pixel_rate是否大于0.01, 图片是否存在
                    # data['white_pixel_rate'] > extract_min_area_rate and 
                    if data['white_pixel_rate'] / data['connected_regions'] > extract_min_area_rate_muitl_regions and os.path.exists(f"/data/dengjiru/data/LMG_semseg_1215/mask_256/{dataset_name}/{data['mask_name']}"):
                        # 将符合条件的数据写入输出文件
                        if dataset_name == 'sa1b' and data['object_name'] in extract_prob and random.random() > extract_prob[data['object_name']]:
                            continue
                        outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                
                break

if __name__ == "__main__":
    input_folder = '/data/dengjiru/data/LMG_semseg_1215/jsonl_totrain_1216'  # 替换为实际的输入文件夹路径
    output_folder = '/data/dengjiru/data/LMG_semseg_1215/jsonl_test'  # 替换为实际的输出文件夹路径
    process_jsonl_files(input_folder, output_folder)
