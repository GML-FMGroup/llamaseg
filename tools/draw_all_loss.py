import re  
import matplotlib.pyplot as plt  
import os  
  
# 假设log文件名为'training.log'，输出目录为'plots'  
log_file = '/data/dengjiru/project/LlamaGen_SAM_0909/results/0909-2200-jsonl_cocostuff_1k_41-GPT-B/log.txt'  
output_dir = '/data/dengjiru/project/LlamaGen_SAM_0909/vis_output'  
start_step = 0
end_step = 3000000
# if 'GPT-B' in log_file:
#     step_per_epoch = 9400
# elif 'GPT-XL' in log_file:
#     step_per_epoch = 75350
# step_per_epoch = 18850
  
if not os.path.exists(output_dir):  
    os.makedirs(output_dir)  
  
# 用于存储step和各个loss的列表  
steps = []  
train_losses = []  
weight_decay_losses = []  
total_losses = []  
token_accuracy = []
epoch_ends = [] 
  
# 读取log文件  
with open(log_file, 'r') as file:  
    for line in file:  
        # 使用正则表达式匹配包含step、Train Loss等信息的行  
        # match = re.match(r'.*\[[^m]*(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[^m]*\]\s*\(step=(\d+)\).*Train Loss: ([\d.]+), Weight_decay Loss: ([\d.]+), Total Loss: ([\d.]+)', line)  
        match = re.search(r'\(step=(\d+)\).*Train Loss: ([\d.]+), Weight_decay Loss: ([\d.]+), Total Loss: ([\d.]+), Token Accuracy: ([\d.]+)', line)  
        # if match is not None:
        #     print(match.group())
        if match:
            # if int(match.group(1)) <= start_step:
            #     continue
            # # 每隔100
            # if int(match.group(1)) % 100 == 0:
            #     step = (step + int(match.group(1))) / 2
            #     train_loss = (train_loss + float(match.group(2))) / 2
            #     weight_decay_loss = (weight_decay_loss + float(match.group(3))) / 2
            #     total_loss = (total_loss + float(match.group(4))) / 2
                
            #     # print(step)
            #     # print(train_loss)
            #     # print(weight_decay_loss)
            #     # print(total_loss)
            #     # if step > 150:
            #     #     break

            #     steps.append(step)  
            #     train_losses.append(train_loss)  
            #     weight_decay_losses.append(weight_decay_loss)  
            #     total_losses.append(total_loss)  
            
            # else:
            #     step = int(match.group(1))  
            #     train_loss = float(match.group(2))  
            #     weight_decay_loss = float(match.group(3))  
            #     total_loss = float(match.group(4))  
          
            step = int(match.group(1))  
            train_loss = float(match.group(2))  
            weight_decay_loss = float(match.group(3))  
            total_loss = float(match.group(4))  
            # accutacy = float(match.group(5))  
            
            # print(step)
            # print(train_loss)
            # print(weight_decay_loss)
            # print(total_loss)
            if step < start_step:
                continue
            elif step > end_step:
                break

            steps.append(step)  
            train_losses.append(train_loss)  
            weight_decay_losses.append(weight_decay_loss)  
            total_losses.append(total_loss) 
            # token_accuracy.append(accutacy) 

            # # 检查当前step是否是step_per_epoch的倍数（Epoch整数）
            # if step % step_per_epoch == 0:  
            #     epoch_ends.append(step) 
  
# 绘制三个loss的折线图  
plt.figure(figsize=(15, 9))  
  
# Train Loss 图  
plt.subplot(2, 2, 1)  
plt.plot(steps, train_losses, label='Train Loss')  
plt.title('Train Loss Over Steps')  
plt.xlabel('Step')  
plt.ylabel('Loss')  
plt.grid(True)  
plt.legend()  

# 在每个Epoch结束的位置画竖线  
for epoch_end in epoch_ends:  
    plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 
  
# Weight Decay Loss 图  
plt.subplot(2, 2, 2)  
plt.plot(steps, weight_decay_losses, label='Weight Decay Loss')  
plt.title('Weight Decay Loss Over Steps')  
plt.xlabel('Step')  
plt.ylabel('Loss')  
plt.grid(True)  
plt.legend()  

# 在每个Epoch结束的位置画竖线  
for epoch_end in epoch_ends:  
    plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 

# Total Loss 图  
plt.subplot(2, 2, 3)  
plt.plot(steps, total_losses, label='Total Loss')  
plt.title('Total Loss Over Steps')  
plt.xlabel('Step')  
plt.ylabel('Loss')  
plt.grid(True)  
plt.legend()

# 在每个Epoch结束的位置画竖线  
for epoch_end in epoch_ends:  
    plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 

# Total Loss 图  
# plt.subplot(2, 2, 4)  
# plt.plot(steps, token_accuracy, label='Token Accuracy')  
# plt.title('Token Accuracy Over Steps')  
# plt.xlabel('Step')  
# plt.ylabel('Loss')  
# plt.grid(True)  
# plt.legend()

# # 在每个Epoch结束的位置画竖线  
# for epoch_end in epoch_ends:  
#     plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 
  
# 调整子图布局  
plt.tight_layout()  

which_train = log_file.split('/')[-2]
# 保存图表  
plt.savefig(os.path.join(output_dir, f'{which_train}-{start_step}-{end_step}.png'))  
plt.close()  
  
print("Loss plots saved to", os.path.join(output_dir, f'{which_train}-{start_step}-{end_step}.png'))

