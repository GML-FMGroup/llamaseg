import re  
import matplotlib.pyplot as plt  
import os  
  
# 假设log文件名为'training.log'，输出目录为'plots'  
log_file = '/data/dengjiru/project/LMG_1215_patchemb/results/1215-1558-ade20k-GPT-XL/log.txt'
output_dir = '/data/dengjiru/project/LMG_1215_patchemb/vis_output'  
start_step = 0
end_step = 3000000

step_per_epoch = 900
  
if not os.path.exists(output_dir):  
    os.makedirs(output_dir)  
  
# 用于存储step和各个loss的列表  
steps = []  
train_losses = []  
token_accuracy = []
epoch_ends = [] 
  
# 读取log文件  
with open(log_file, 'r') as file:  
    for line in file:  
        # 使用正则表达式匹配包含step、Train Loss等信息的行  
        match = re.search(r'\(step=(\d+)\).*Train Loss: ([\d.]+), Token Accuracy: ([\d.]+)', line)  

        if match:          
            step = int(match.group(1))  
            train_loss = float(match.group(2))
            accutacy = float(match.group(3))  
            
            if step < start_step:
                continue
            elif step > end_step:
                break

            steps.append(step)  
            train_losses.append(train_loss)
            token_accuracy.append(accutacy) 

            # 检查当前step是否是step_per_epoch的倍数（Epoch整数）
            if step_per_epoch is not None and step % step_per_epoch == 0:  
                epoch_ends.append(step) 
        

  
# 绘制loss的折线图  
plt.figure(figsize=(10, 10))  
  
# Train Loss 图  
plt.subplot(2, 1, 1)  
plt.plot(steps, train_losses, label='Train Loss')  
plt.title('Train Loss Over Steps')  
plt.xlabel('Step')  
plt.ylabel('Loss')  
plt.grid(True)  
plt.legend()  

# 在每个Epoch结束的位置画竖线  
for epoch_end in epoch_ends:  
    plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 
  
# token_accuracy图  
plt.subplot(2, 1, 2)  
plt.plot(steps, token_accuracy, label='Token Accuracy')  
plt.title('Token Accuracy Over Steps')  
plt.xlabel('Step')  
plt.ylabel('Token Accuracy')  
plt.grid(True)  
plt.legend()  

# 在每个Epoch结束的位置画竖线  
for epoch_end in epoch_ends:  
    plt.axvline(x=epoch_end, color='red', linestyle='--', linewidth=1) 
  
# 调整子图布局  
plt.tight_layout()  

which_train = log_file.split('/')[-2]
# 保存图表  
plt.savefig(os.path.join(output_dir, f'{which_train}-{start_step}-{end_step}.png'))  
plt.close()  
  
print("Loss plots saved to", os.path.join(output_dir, f'{which_train}-{start_step}-{end_step}.png'))

