import numpy as np

a = np.load("/data/dengjiru/data/LMG_semseg_1215/mask_code_384/ade20k/0_3.npy")

print(a.shape, a)



# import torch

# max_seq_length = 10
# text_feature_max_len = 4
# feat_len = 2
# code_len = 2

# feat_len = code_len + feat_len + 2
# emb_mask = torch.zeros((text_feature_max_len + code_len + 2,))
# emb_mask[-feat_len:] = 1
# attn_mask = torch.tril(torch.ones(max_seq_length, max_seq_length))
# T = text_feature_max_len + code_len + 2
# attn_mask[:, :T] = attn_mask[:, :T] * emb_mask.unsqueeze(0)
# eye_matrix = torch.eye(max_seq_length, max_seq_length)
# attn_mask = attn_mask * (1 - eye_matrix) + eye_matrix

# print(attn_mask)


# import torch
# import numpy as np
# iuput_text_feat_path = "/data/dengjiru/data/LMG_semseg_1212/t5_text_feature/cocostuff/0_8.npy"
# text_feat = torch.from_numpy(np.load(iuput_text_feat_path))
# text_feat_len = text_feat.shape[1] 
# feat_len = min(120, text_feat_len)
# # text_feat_padding[:, -feat_len:] = text_feat[:, :feat_len]

# print(text_feat.shape, text_feat)


# import os
# import numpy as np

# def check_npy_files_in_directory(directory):
#     # 获取目录中的所有文件
#     files = os.listdir(directory)
    
#     # 遍历每一个文件
#     for file in files:
#         # 检查文件扩展名是否为.npy
#         if file.endswith('.npy'):
#             # 构造文件的完整路径
#             file_path = os.path.join(directory, file)
            
#             # 读取.npy文件
#             data = np.load(file_path)
            
#             # 打印文件名和数据维度
#             # print(f"File: {file}, Dimension: {data.shape}")
            
#             # 检查数据维度是否为256（假设你指的是某个特定维度为256，这里以第一个维度为例）
#             if len(data.shape) == 1 and data.shape[0] == 256:
#                 # print(f"The data in {file} has a single dimension of 256.")
#                 pass
#             elif len(data.shape) > 1 and 256 in data.shape:
#                 print(f"The data in {file} has a dimension of 256 (one of the dimensions).")
#             else:
#                 print(f"The data in {file} does not have a dimension of 256.")

# # 指定你的文件夹路径
# directory_path = '/data/dengjiru/data/LMG_semseg_1212/image_code_256/cocostuff'

# # 调用函数检查
# check_npy_files_in_directory(directory_path)