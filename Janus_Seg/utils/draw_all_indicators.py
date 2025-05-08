import re
import matplotlib.pyplot as plt
import numpy as np
import os


train_res = '0506-0130-7B-'

log_file_path = f'Janus_Seg/results/{train_res}/log.txt'
output_path = f'Janus_Seg/vis_output/{train_res}.png'
multi_step_record = 50
start_step = 0
end_step = np.inf
# end_step = 60000
# steps_per_epoch = np.inf
steps_per_epoch = None

def parse_log_file(log_file_path):
    steps = []
    vq_losses = []
    val_losses = []
    weight_decays = []
    train_token_accs = []
    val_token_accs = []
    epoch_steps = []
    avg_steps = []
    avg_vq_losses = []
    train_mean_ious = []
    val_men_ious = []
    lm_losses = []
    epoch_markers = []
    lrs = []
    current_epoch_steps = 0
    step_counter = 0
    vq_loss_sum = 0

    with open(log_file_path, 'r') as file:
        lines = file.readlines()

    # Step 1: Find the number of steps per epoch
    global steps_per_epoch
    if steps_per_epoch == None:
        have_1_epoch = False
        for i, line in enumerate(lines):
            if "Beginning epoch 1..." in line:
                step_line = i-1
                while step_line > 0:
                    prev_line = lines[step_line]
                    match = re.search(r"step=(\d+)", prev_line)
                    if match:
                        steps_per_epoch = int(match.group(1))
                        have_1_epoch = True
                        break
                    else:
                        step_line -= 1
        if not have_1_epoch:
            steps_per_epoch = np.inf
    print("steps per Epoch:", steps_per_epoch)

    # Step 2: Extract steps and losses
    for line in lines:
        if '(step' not in line:
            continue
        pattern = r'\d+\.\d+|\d+'
        matches = re.finditer(pattern, line)
        numbers = [float(match.group()) for match in matches][6:]

        if numbers != []:
            step, vq_loss, train_token_acc, _, lm_loss, _, val_loss, val_token_acc, _, lr = numbers
            # step, vq_loss, train_token_acc, _, lm_loss, _, val_loss, val_token_acc, _ = numbers

            if vq_loss > 10:
                continue

            if step < start_step or step > end_step:
                continue

            steps.append(step)
            vq_losses.append(vq_loss)
            lm_losses.append(lm_loss)
            val_losses.append(val_loss)
            # weight_decays.append(weight_decay)
            train_token_accs.append(train_token_acc)
            val_token_accs.append(val_token_acc)
            # train_mean_ious.append(train_mean_iou)
            # val_men_ious.append(val_men_iou)
            # lrs.append(lr)

            # Check if this step is the last step of an epoch
            if step % steps_per_epoch == 0:
                epoch_markers.append(step)

            # Calculate average loss every X steps
            vq_loss_sum += vq_loss
            step_counter += 1
            if step_counter == multi_step_record:
                avg_steps.append(step)
                avg_vq_losses.append(vq_loss_sum / multi_step_record)
                vq_loss_sum = 0
                step_counter = 0

    return steps, vq_losses, train_token_accs, lm_losses, val_losses, val_token_accs, avg_steps, avg_vq_losses, epoch_markers, steps_per_epoch, lrs


def plot_loss_curves(steps, vq_losses, train_token_accs, lm_losses, val_losses, val_token_accs, avg_steps, avg_vq_losses, epoch_markers, steps_per_epoch, lrs, output_path):
    # 绘制折线图  
    plt.figure(figsize=(15, 9))  
    
    # Loss 图  
    plt.subplot(2, 2, 1)  
    plt.plot(steps, vq_losses, color='#1f77b4', label='Train Loss', zorder=1) #, alpha=0.3
    plt.plot(steps, val_losses, color='#ff7f0e', label='Val Loss', zorder=2)
    plt.title('Loss Over Steps')  
    plt.xlabel('Step')  
    plt.ylabel('Loss')  
    # plt.xlim(-steps[-1]/100, steps[-1]*1.01)
    # plt.yticks(np.arange(0.9, 1.9, 0.1))
    plt.grid(True)  
    plt.legend(loc=0)
    plt.tight_layout()

    # 在每个Epoch结束的位置画竖线  
    for marker in epoch_markers:
        plt.axvline(x=marker, color='r', linestyle='--', alpha=0.5, zorder=1.5)
    
    # # Weight Decay 图  
    # plt.subplot(2, 2, 2)  
    # plt.plot(steps, weight_decays, label='Weight Decay')  
    # plt.title('Params L2 Norm(Weight Decay) Over Steps')  
    # plt.xlabel('Step')  
    # plt.ylabel('L2 Norm')  
    # plt.grid(True)  
    # plt.legend()  

    # # 在每个Epoch结束的位置画竖线  
    # for marker in epoch_markers:
    #     plt.axvline(x=marker, color='r', linestyle='--', alpha=0.5, zorder=1.5)

    # Token ACC 图
    plt.subplot(2, 2, 3)  
    plt.plot(steps, train_token_accs, color='#1f77b4', label='Train token ACC', zorder=2)
    plt.plot(steps, val_token_accs, color='#ff7f0e', label=f'Val token ACC', zorder=2)
    plt.title('Token ACC Over Steps')  
    plt.xlabel('Step')  
    plt.ylabel('Token ACC')  
    # plt.yticks(np.arange(0.5, 0.7, 0.01))
    plt.grid(True)  
    plt.legend()

    # 在每个Epoch结束的位置画竖线  
    for marker in epoch_markers:
        plt.axvline(x=marker, color='r', linestyle='--', alpha=0.5, zorder=1.5)

    # # IoU 图
    # plt.subplot(2, 2, 4)  
    # plt.plot(steps, train_mean_ious, color='#1f77b4', label='Train IoU', zorder=2)
    # plt.plot(steps, val_men_ious, color='#ff7f0e', label=f'Val IoU', zorder=2)
    # plt.title('IoU Over Steps')  
    # plt.xlabel('Step')  
    # plt.ylabel('IoU')  
    # plt.yticks(np.arange(0, 1.1, 0.1))
    # plt.grid(True)  
    # plt.legend()

    # # 在每个Epoch结束的位置画竖线  
    # for marker in epoch_markers:
    #     plt.axvline(x=marker, color='r', linestyle='--', alpha=0.5, zorder=1.5)

    
    # 调整子图布局  
    plt.tight_layout()  
    plt.savefig(output_path)


def main():
    os.makedirs('./vis_output', exist_ok=True)
    steps, vq_losses, train_token_accs, lm_losses, val_losses, val_token_accs, avg_steps, avg_vq_losses, epoch_markers, steps_per_epoch, lrs = parse_log_file(log_file_path)
    plot_loss_curves(steps, vq_losses, train_token_accs, lm_losses, val_losses, val_token_accs, avg_steps, avg_vq_losses, epoch_markers, steps_per_epoch, lrs, output_path)
    print(steps[-1])
    print(log_file_path)
    print(output_path)

if __name__ == "__main__":
    main()