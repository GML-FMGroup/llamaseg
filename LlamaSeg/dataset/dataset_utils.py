from PIL import Image 
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from scipy.ndimage import label as ndlb
import re
import numpy as np
import torch
import random
import os

# 需要修改的配置
# --------------------------------------------------------------------------------------------------------------
# 现有数据集的原始图片目录
exist_image_data_root_path = "path_to_exist_dataset"

# 整理后的训练数据，包括mask和jsonl；
# 另外还有refclef数据集的原始图片，因为原始的refclef目录有多层嵌套，因此提取出来集中放在general_dataset/original_image下
exist_train_data_root_path = "path_to_train_dataset"

# 我们生成SA-1B数据的图片和mask目录。
sa_image_data_root_path = "path_to_sa_dataset"
# --------------------------------------------------------------------------------------------------------------






train_original_image_path = {
    "cocostuff": f"{exist_image_data_root_path}/general_dataset/coco/train2017",
    "ade20k": f"{exist_image_data_root_path}/general_dataset/ade20k/images/training",
    "refcoco": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcoco+": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcocog": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refclef": f"{exist_train_data_root_path}/original_image/refclef",
    "sa": f"{sa_image_data_root_path}/original_image",
    "lvis": f"{exist_image_data_root_path}/general_dataset/coco/train2017",
    "pascalpart": f"{exist_image_data_root_path}/general_dataset/vlpart/pascal_part/VOCdevkit/VOC2010/JPEGImages",
}


val_original_image_path = {
    "cocostuff": f"{exist_image_data_root_path}/general_dataset/coco/val2017",
    "ade20k": f"{exist_image_data_root_path}/general_dataset/ade20k/images/validation",
    "refcoco": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcoco+": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcocog": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "ade847": f"{exist_image_data_root_path}/general_dataset/ade20k/images/validation",
    "pc459": f"{exist_image_data_root_path}/open_vocabulary_val_dataset/VOCdevkit/VOC2010/JPEGImages",
    "pc59": f"{exist_image_data_root_path}/open_vocabulary_val_dataset/VOCdevkit/VOC2010/JPEGImages",
    "voc": f"{exist_image_data_root_path}/open_vocabulary_val_dataset/VOCdevkit/VOC2012/JPEGImages",
}


text_prompts = [
    "Segment the {object_name} in the provided image.",
    "Produce a segmentation mask for the {object_name}.",
    "Output the segmentation mask corresponding to the {object_name}.",
    "Locate the {object_name} and generate a segmentation mask.",
    "Provide a segmentation mask for the {object_name}.",
    "Create a mask that highlights the {object_name} from the given image.",
    "Output a mask for the {object_name} in the provided image.",
    "Identify the {object_name} and generate a segmentation mask.",
    "Show the segmentation mask for the {object_name}.",
    "Extract the {object_name} and output a segmentation mask.",
]


def crop_image(bbox, iuput_image, output_mask_image, target_size=256):
    image_width, image_height = iuput_image.size
    x1, y1, x2, y2 = bbox
    mask_w = y2 - y1
    mask_h = x2 - x1

    if image_width > image_height:
        # 先确定缩小的范围，这里会用transforms的resize，传入短边长度。
        # 短边长度最短是target_size（整幅图缩最小）；最长是刚好可以把mask占满，根据mask和整幅图的比例关系，确定此时整幅图的宽度
        if mask_h <= target_size:
            scale_h = image_height
        else:
            scale_h = int(image_height * target_size / mask_h)

        # print(index, current_data, scale_h, image_width, image_height)
        random_scale_h = random.randint(target_size, scale_h)
        # random_scale_h = random.randint(target_size, image_height)
        iuput_image = transforms.Resize(random_scale_h)(iuput_image)
        output_mask_image = transforms.Resize(random_scale_h)(output_mask_image)
    else:
        if mask_w <= target_size:
            scale_w = image_width
        else:
            scale_w = int(image_width * target_size / mask_w)
        random_scale_w = random.randint(target_size, scale_w)
        iuput_image = transforms.Resize(random_scale_w)(iuput_image)
        output_mask_image = transforms.Resize(random_scale_w)(output_mask_image)

    mask = np.array(output_mask_image)
    image_width, image_height = iuput_image.size

    # 根据各个连通区，确定要裁剪的区域
    labeled_array, num_features = ndlb(mask)
    cut_areas = []
    for feature in range(1, num_features + 1):
        # 创建当前连通区的掩码
        current_feature_mask = (labeled_array == feature).astype(int)
        x1, y1, x2, y2 = get_numpy_bounding_box(current_feature_mask)
        cut_areas.append(
            {
                "y_min": min(max(y2 - target_size, 0), y1),
                "y_max": max(min(y1 + target_size, image_width), y2) - target_size,
                "x_min": min(max(x2 - target_size, 0), x1),
                "x_max": max(min(x1 + target_size, image_height), x2) - target_size
            }
        )
    cut_area = random.choice(cut_areas)
    random_cut_y = random.randint(cut_area["y_min"], cut_area["y_max"])
    random_cut_x = random.randint(cut_area["x_min"], cut_area["x_max"])
    crop_iuput_image = transforms.functional.crop(iuput_image, random_cut_x, random_cut_y, target_size, target_size)
    crop_output_mask_image = transforms.functional.crop(output_mask_image, random_cut_x, random_cut_y, target_size, target_size) 

    return crop_iuput_image, crop_output_mask_image


def clean_text(text, ds):
    if 'ref' in ds:
        text = text.replace(' , 000', "000")
        text = re.sub(r'(\d)(00)', r'\1:\2', text)
    text = text.replace("the the ", "the ")
    text = text.replace("the this", "the")
    text = text.replace("the is", "the")
    text = text.replace("the a ", "the ")
    text = text.replace("the an ", "the ")
    text = text.replace("the my", "the")
    text = text.replace("wasnt", "wasn't")
    text = text.replace("thatto", "that to")
    text = re.sub(r'\bno\s(\d+)\b', lambda m: f'No.{m.group(1)}', text, flags=re.IGNORECASE)
    text = text.replace(" is ", "")
    text = text.replace("can ' t", "can't")
    text = text.replace("t - shirt", "t-shirt")
    text = text.replace(" ' s ", "'s ").replace(" 's ", "'s ")
    text = text.replace("o ' clock", "o'clock")
    text = text.replace("o clock", "o'clock")
    text = text.replace(" 'll", "'ll")
    text = text.replace("let 's", "let's")
    text = text.replace(" ;", ";")
    text = text.replace(" ,", ",")
    text = text.replace(" ?", "?")
    text = text.replace(" .", ".")
    text = text.replace(" !", "!")
    text = text.replace("&", "and")
    text = text.replace(" >", "")
    text = text.replace("( ? ) ", "")
    text = text.replace("of the image in the provided image", "of the image")
    text = text.replace("of the image from the given image", "of the image")
    return text


def resize_and_pad_image(original_image, target_size, mode='RGB'):
    original_width, original_height = original_image.size
    scale_ratio = target_size / max(original_width, original_height)
    scaled_width = int(original_width * scale_ratio)
    scaled_height = int(original_height * scale_ratio)
    scaled_image = original_image.resize((scaled_width, scaled_height))
    black_canvas = Image.new(mode, (target_size, target_size), 'black')
    black_canvas.paste(scaled_image, (0, 0))
    return black_canvas


def get_numpy_bounding_box(mask):
    # 找到所有值为1的元素的坐标
    indices = np.where(mask > 0)
    # print(indices)
    # 获取最小和最大的x, y值
    if indices[0].shape[0] == 0:
        return [0, 0, 0, 0]
    min_x, min_y = indices[0].min(), indices[1].min()
    max_x, max_y = indices[0].max(), indices[1].max()
    return [int(min_x), int(min_y), int(max_x), int(max_y)]


def show_mask(image, mask):
    threshold = 0.6
    mask = mask[:, :, 0]
    new_image = image.copy()
    mask_color = [255, 0, 0]
    mask_image = np.zeros_like(image)
    mask_image[mask > 127] = mask_color
    for c in range(3):
        new_image[:, :, c] = np.where(mask > 127, 
                                        mask_image[:, :, c] * threshold + image[:, :, c] * (1 - threshold), 
                                        new_image[:, :, c])
    return Image.fromarray(new_image, mode='RGB')


def visualize_images(original_image, original_mask, stacked_image, gen_mask, stacked_gen_mask, text, save_dir, save_name):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title('Original Image', fontsize=16)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(original_mask) # , cmap='gray'
    axes[0, 1].set_title('Original GT Mask', fontsize=16)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(stacked_image)
    axes[0, 2].set_title(f'Stacked Original GT Mask', fontsize=16)
    axes[0, 2].axis('off')

    axes[1, 0].imshow(original_image)
    axes[1, 0].set_title(f'Original Image', fontsize=16)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(gen_mask)
    axes[1, 1].set_title('Generate Output Mask', fontsize=16)
    axes[1, 1].axis('off')

    axes[1, 2].imshow(stacked_gen_mask)
    axes[1, 2].set_title('Stacked Generate Mask', fontsize=16)
    axes[1, 2].axis('off')

    plt.suptitle(f'{text}', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.subplots_adjust(hspace=0.2)
    
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{save_name}.png'))
    plt.close(fig)


def denormalize(tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]):
    denorm = tensor.clone()
    if type(mean) == list:
        if len(denorm.shape) == 3:
            for t, m, s in zip(denorm, mean, std):
                t.mul_(s).add_(m)
        elif len(denorm.shape) == 4:
            for im in denorm:
                for t, m, s in zip(im, mean, std):
                    t.mul_(s).add_(m)
    else:
        denorm.mul_(mean).add_(std)
    return torch.clamp(denorm, 0, 1)


# TP(intersection)：预测为k类且真实为k类的像素数。
# FP：预测为k类但真实非k类的像素数。
# FN：真实为k类但预测非k类的像素数。
def calculate_iou(mask1, mask2, return_both=False):
    """
    计算两个形状相同的 mask 之间的 IoU。

    参数:
    mask1 (torch.Tensor): 第一个 mask，形状为 (H, W) 或 (B, H, W)。
    mask2 (torch.Tensor): 第二个 mask，形状为 (H, W) 或 (B, H, W)。
    origin_mask_size: masks原始的像素大小

    返回:
    iou (torch.Tensor): 计算得到的 IoU 值，形状为 (B,) 或 标量。
    """
    # 确保两个 mask 的形状相同
    assert mask1.shape == mask2.shape, f"两个 mask 的形状必须相同 {mask1.shape} {mask2.shape}"
    mask1[mask1 > 1] == 1
    mask1[mask1 < 1] == 0
    area_mask1 = mask1.sum(dim=(-1, -2))
    mask2[mask2 > 1] == 1
    mask2[mask2 < 1] == 0
    area_mask2 = mask2.sum(dim=(-1, -2))

    # 计算交集
    intersection = torch.logical_and(mask1, mask2).sum(dim=(-1, -2))
    # 计算并集
    union = torch.logical_or(mask1, mask2).sum(dim=(-1, -2))

    fp = area_mask1 - intersection
    fn = area_mask2 - intersection

    if return_both:
        return (intersection + 1e-7).float().cpu().tolist(), (union + 1e-7).float().cpu().tolist(), fp.float().cpu().tolist(), fn.float().cpu().tolist()
    else:
        # 计算 IoU
        iou = (intersection.float() + 1e-7) / (union.float() + 1e-7)
        return iou.cpu()


def calculate_resize_factor_and_put_zeros(tensor, origin_shape):
    # 获取原始tensor的形状
    tensor_size = tensor.shape[0]
    
    # h, w
    original_height, original_width = origin_shape
    
    # 计算最长边的比例
    scale_factor = min(original_height, original_width) / max(original_height, original_width)
    # print(scale_factor)

    if original_height > original_width:
        # crop_height = tensor_size
        crop_width = int(tensor_size * scale_factor)
        tensor[:, crop_width:] = 0
    else:
        crop_height = int(tensor_size * scale_factor)
        # crop_width = tensor_size
        tensor[crop_height:, :] = 0
    # print(crop_width, crop_height)

    return tensor


def get_sa_path(sa_dir_num, image_or_mask):
    end_str = ''
    if sa_dir_num >= 0 and sa_dir_num <= 120:
        end_str = '_0_120'
    elif sa_dir_num >= 121 and sa_dir_num <= 149:
        end_str = '_121_149'
    elif sa_dir_num >= 150 and sa_dir_num <= 180:
        end_str = '_150_180'
    elif sa_dir_num >= 181 and sa_dir_num <= 200:
        end_str = '_181_200'
    elif sa_dir_num >= 201 and sa_dir_num <= 220:
        end_str = '_201_220'
    elif sa_dir_num >= 221 and sa_dir_num <= 235:
        end_str = '_221_235'

    # "sa": f"{sa_image_data_root_path}/original_image",
    base_path = train_original_image_path['sa']
    if image_or_mask == 'mask':
        base_path = base_path.replace('original_image', 'original_mask')

    return base_path + end_str

    
