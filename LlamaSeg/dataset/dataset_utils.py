from PIL import Image 
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from scipy.ndimage import label as ndlb
import re
import numpy as np
import torch
import cv2
import random
import os
from typing import List


# The image directory of the existing dataset
exist_image_data_root_path = "path_to_exist_dataset"

# Organized training data, including mask, jsonl and images of the refclef dataset
exist_train_data_root_path = "path_to_train_dataset"

# The image and mask directory of the generated SA-1B data
sa_image_data_root_path = "path_to_sa_dataset"


train_original_image_path = {
    "cocostuff": f"{exist_image_data_root_path}/general_dataset/coco/train2017",
    "ade20k": f"{exist_image_data_root_path}/general_dataset/ade20k/images/training",
    "refcoco": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcoco+": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcocog": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refclef": f"{exist_train_data_root_path}/original_image/refclef",
    "sa": f"{sa_image_data_root_path}/original_image",
}


val_original_image_path = {
    "cocostuff": f"{exist_image_data_root_path}/general_dataset/coco/val2017",
    "ade20k": f"{exist_image_data_root_path}/general_dataset/ade20k/images/validation",
    "refcoco": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcoco+": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
    "refcocog": f"{exist_image_data_root_path}/general_dataset/refer_seg/images/mscoco/images/train2014",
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


def crop_image(bbox: np.ndarray, iuput_image: Image.Image, output_mask_image: Image.Image, target_size: int = 256):
    image_width, image_height = iuput_image.size
    x1, y1, x2, y2 = bbox
    mask_w = y2 - y1
    mask_h = x2 - x1

    # Determine the image scaling range using the resize transform from transforms, passing in the shorter side length.
    # The minimum shorter side length is target_size (image scaled to its smallest).
    # The maximum shorter side length is the value that just fills the white region of the mask.
    # The current full image width is calculated based on the ratio between the mask and the entire image.
    if image_width > image_height:
        if mask_h <= target_size:
            scale_h = image_height
        else:
            scale_h = int(image_height * target_size / mask_h)

        if target_size >= scale_h:
            iuput_image = iuput_image.resize((target_size, target_size))
            output_mask_image = output_mask_image.resize((target_size, target_size))
            return iuput_image, output_mask_image

        # Randomly narrow down the range
        random_scale_h = random.randint(target_size, scale_h)
        iuput_image = transforms.Resize(random_scale_h)(iuput_image)
        output_mask_image = transforms.Resize(random_scale_h)(output_mask_image)
    else:
        if mask_w <= target_size:
            scale_w = image_width
        else:
            scale_w = int(image_width * target_size / mask_w)

        if target_size >= scale_w:
            iuput_image = iuput_image.resize((target_size, target_size))
            output_mask_image = output_mask_image.resize((target_size, target_size))
            return iuput_image, output_mask_image

        # Randomly narrow down the range
        random_scale_w = random.randint(target_size, scale_w)
        iuput_image = transforms.Resize(random_scale_w)(iuput_image)
        output_mask_image = transforms.Resize(random_scale_w)(output_mask_image)

    mask = np.array(output_mask_image)
    image_width, image_height = iuput_image.size

    # Crop the mask based on the connected area
    labeled_array, num_features = ndlb(mask)
    cut_areas = []
    for feature in range(1, num_features + 1):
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


def clean_text(text: str, dataset: str = None):
    text = text.replace("the the ", "the ")
    text = text.replace("the this", "the")
    text = text.replace("the is", "the")
    text = text.replace("the a ", "the ")
    text = text.replace("the an ", "the ")
    text = text.replace("the my", "the")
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


def resize_and_pad_image(original_image: Image.Image, target_size: int, mode: str = 'RGB'):
    original_width, original_height = original_image.size
    scale_ratio = target_size / max(original_width, original_height)
    scaled_width = int(original_width * scale_ratio)
    scaled_height = int(original_height * scale_ratio)
    scaled_image = original_image.resize((scaled_width, scaled_height))
    black_canvas = Image.new(mode, (target_size, target_size), 'black')
    black_canvas.paste(scaled_image, (0, 0))
    return black_canvas


def get_numpy_bounding_box(mask: np.ndarray):
    indices = np.where(mask > 0)
    if indices[0].shape[0] == 0:
        return [0, 0, 0, 0]
    min_x, min_y = indices[0].min(), indices[1].min()
    max_x, max_y = indices[0].max(), indices[1].max()
    return [int(min_x), int(min_y), int(max_x), int(max_y)]


def show_mask(image: np.ndarray, mask: np.ndarray):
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


def visualize_images(original_image: np.ndarray, original_mask: np.ndarray, stacked_image: np.ndarray, gen_mask: np.ndarray, 
                    stacked_gen_mask: np.ndarray, text: str, save_dir: str, save_name: str):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(original_image)
    axes[0, 0].set_title('Original Image', fontsize=16)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(original_mask)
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


def denormalize(tensor: torch.Tensor, mean: List = [0.5, 0.5, 0.5], std: List = [0.5, 0.5, 0.5]):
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


def calculate_iou(mask1: torch.Tensor, mask2: torch.Tensor, return_both: bool = False):
    """
    Compute the IoU (Intersection over Union) between two masks.
    Args:
        mask1 (torch.Tensor): First mask tensor with shape (H, W) or (B, H, W).
        mask2 (torch.Tensor): Second mask tensor with shape (H, W) or (B, H, W).
        origin_mask_size: Original pixel dimensions of the masks.
    Returns:
        iou (torch.Tensor): Computed IoU value(s), shaped as (B,) or a scalar.
    """
    assert mask1.shape == mask2.shape, f"The shape of two masks must be the same. {mask1.shape} {mask2.shape}"
    intersection = torch.logical_and(mask1, mask2).sum(dim=(-1, -2))
    union = torch.logical_or(mask1, mask2).sum(dim=(-1, -2))

    if return_both:
        return (intersection + 1e-7).float().cpu().tolist(), (union + 1e-7).float().cpu().tolist()
    else:
        iou = (intersection.float() + 1e-7) / (union.float() + 1e-7)
        return iou.cpu()


def calculate_resize_factor_and_put_zeros(tensor: torch.Tensor, origin_shape: torch.Size):
    tensor_size = tensor.shape[0]
    original_height, original_width = origin_shape
    scale_factor = min(original_height, original_width) / max(original_height, original_width)
    if original_height > original_width:
        crop_width = int(tensor_size * scale_factor)
        tensor[:, crop_width:] = 0
    else:
        crop_height = int(tensor_size * scale_factor)
        tensor[crop_height:, :] = 0
    return tensor


def get_sa_path(sa_dir_num: int, image_or_mask: str):
    if sa_dir_num <= 120:
        base_path = train_original_image_path['sa']
        if image_or_mask == 'mask':
            base_path = base_path.replace('original_image', 'original_mask')
        return base_path

    end_str = ''
    if sa_dir_num >= 121 and sa_dir_num <= 149:
        end_str = '_121_150'
    elif sa_dir_num >= 150 and sa_dir_num <= 180:
        end_str = '_150_180'
    elif sa_dir_num >= 181 and sa_dir_num <= 200:
        end_str = '_181_200'
    elif sa_dir_num >= 201 and sa_dir_num <= 220:
        end_str = '_201_220'
    elif sa_dir_num >= 221 and sa_dir_num <= 235:
        end_str = '_221_235'

    base_path = train_original_image_path['sa']
    if image_or_mask == 'mask':
        base_path = base_path.replace('original_image', 'original_mask')

    return base_path + end_str

    
