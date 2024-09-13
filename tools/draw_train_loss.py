import re  
import matplotlib.pyplot as plt  
import os  
  
# 文件路径和输出图片路径  
file_path = '/data/dengjiru/project/LlamaGen_SAM_0909/results/0909-1804-jsonl_cocostuff_1k_41-GPT-B/log.txt'  # 修改为你的日志文件路径  
output_dir = '/data/dengjiru/project/LlamaGen_SAM_0909/vis_output'  # 输出图片的目录，如果不存在则创建  
if not os.path.exists(output_dir):  
    os.makedirs(output_dir)  
output_file = os.path.join(output_dir, file_path.split('/')[-2].split('-')[0]+'.png')  # 输出的图片文件名  
# output_file = os.path.join(output_dir, file_path.split('/')[-2]+'-train_loss.png')  # 输出的图片文件名  
  
# 用来存储step和Train Loss的列表  
steps = []  
train_losses = []  
epoch_ends = []
step_per_epoch = 9400
  
# 读取文件并处理  
with open(file_path, 'r', encoding='utf-8') as file:  
    for line in file:  
        if 'Train Loss' in line:  
            # 使用正则表达式匹配step和Train Loss  
            match = re.search(r'\(step=(\d+)\) Train Loss: ([0-9.]+)', line)  
            if match:  
                step = int(match.group(1))  

                # if step < 100:
                #     continue
                # elif step > 10000:
                #     break

                if True:
                    train_loss = float(match.group(2))  
                    steps.append(step)  
                    train_losses.append(train_loss)  

                # 检查当前step是否是step_per_epoch的倍数  
                if step_per_epoch and step % step_per_epoch == 0:  
                    epoch_ends.append(step) 
  
# 绘制折线图  
plt.figure(figsize=(20, 5))  
plt.plot(steps, train_losses, marker='.', linestyle='-', color='b', linewidth=1, markersize=2)  
plt.title('Train Loss vs Step')  
plt.xlabel('Step')  
plt.ylabel('Train Loss')  
plt.grid(True)  

# 在每个Epoch结束的位置画竖线  
for epoch_end in epoch_ends:  
    plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 

# 保存图片  
plt.savefig(output_file)  
plt.close()  
  
print(f'Train loss plot saved to {output_file}')