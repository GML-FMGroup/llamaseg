import re
import cv2
import json
import numpy as np
import matplotlib.pyplot as plt
import json
import pycocotools.mask as mask_utils
# from scipy.ndimage import label
from PIL import Image, ImageDraw, ImageFont

def highlight_mask_edge(image_path, mask):
    """
    在cv2读取的RGB图片上绘制红色边缘
    
    参数：
    mask   : numpy数组，取值0/1，形状(H, W)
    image_path : cv2读取后转换的RGB numpy数组，形状(H, W, 3)
    
    返回：
    PIL Image对象：带红色边缘的RGB图像（与原始输入类型解耦）
    """
    # Load the image using OpenCV
    image_brg = cv2.imread(image_path)

    # Convert the image from BGR (OpenCV default) to RGB
    image_np = cv2.cvtColor(image_brg, cv2.COLOR_BGR2RGB)

    img = image_np.copy()
    
    # 转换mask为OpenCV所需格式
    mask_uint8 = (mask * 255).astype(np.uint8)
    
    # 检测外轮廓（注意返回参数兼容性问题）
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 在RGB图像上绘制green轮廓（使用RGB颜色顺序）
    cv2.drawContours(img, contours, -1, (0, 255, 0), max(int((mask.sum())*0.000001), 10))  # 注意颜色参数变化
    
    return Image.fromarray(img)

# def is_valid_word(word):
#     return bool(re.match(r'^[a-zA-Z.]+$', word))
def draw_boxes_on_image(image_path, box):
    """
    在图像上绘制多个红色框。

    参数:
        image_path (str): 图像文件的路径。
        boxes (list): 包含多个边界框的列表，每个框是一个形如 [xmin, ymin, xmax, ymax] 的 numpy 数组。

    返回:
        PIL.Image: 绘制了框的图像。
    """
    # 打开并转换图像为 RGB 格式
    image = Image.open(image_path).convert("RGB")
    
    # 创建 ImageDraw 对象以便绘制
    draw = ImageDraw.Draw(image)
    
    box = box.tolist() if isinstance(box, np.ndarray) else box
    draw.rectangle(box, outline="red", width=5)
    
    # 返回绘制了框的图像
    return image

def write_json(boxes, logits, phrases, save_json_path, file_name):

    header = {
        "image_name":file_name
    }

    data = []
    for i in range(len(phrases)):
        entry = {
            "coordinates": boxes[i],  # Convert tensor row to list
            "score": logits[i],  # Get the score value as a float
            "label": phrases[i]
        }
        data.append(entry)

    # Combine header and data into a single structure
    output_data = {
        "header": header,
        "annotations": data
    }
    # Write data to JSON file
    with open(save_json_path, 'w') as f:
        json.dump(output_data, f, indent=4)


# 将 x, y, width, height 转为 xyxy
def xywh_to_xyxy(boxes):
    """
    Convert an array of boxes from (x, y, width, height) to (x_min, y_min, x_max, y_max).
    """
    x_min, y_min = boxes[0], boxes[1]
    x_max = x_min + boxes[2]
    y_max = y_min + boxes[3]
    return np.array([x_min, y_min, x_max, y_max])

# 计算 IoU
def compute_iou(box1, boxes):
    """
    Compute IoU between one box (xyxy) and a batch of boxes (xyxy).
    """
    boxes = np.array(boxes)  # Convert list of tuples to numpy array
    # Intersection
    inter_x_min = np.maximum(box1[0], boxes[:, 0])
    inter_y_min = np.maximum(box1[1], boxes[:, 1])
    inter_x_max = np.minimum(box1[2], boxes[:, 2])
    inter_y_max = np.minimum(box1[3], boxes[:, 3])
    
    inter_area = np.maximum(inter_x_max - inter_x_min, 0) * np.maximum(inter_y_max - inter_y_min, 0)
    
    # Union
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union_area = box1_area + boxes_area - inter_area
    
    # IoU
    iou = inter_area / np.maximum(union_area, 1e-6)
    return iou

# 主函数：找到最大 IoU 和对应的 box
def find_max_iou(box1, GT_json_path,Iou_ther=0.9):
    """
    Find the maximum IoU and the corresponding box.
    :param box1: A single box in (x_min, y_min, x_max, y_max) format.
    :param boxes_xywh: A batch of boxes in (x, y, width, height) format.
    :return: Maximum IoU and the corresponding box in (x, y, width, height) format.
    """
    # Open and read the JSON file
    with open(GT_json_path, 'r') as f:
        data = json.load(f)  # Parse
    # 提取 annotations 数据
    annotations = data.get("annotations", [])

    # 将 box 作为键，mask 作为值
    result_dict = {}
    for annotation in annotations:
        box = annotation.get("bbox", [])  # 将 bbox 转为不可变的 tuple 以用作字典键
        mask = annotation.get("segmentation")   # 获取 mask
        boxes_xyxy = xywh_to_xyxy(box)

        result_dict[tuple(boxes_xyxy)] = mask

    box_list = list(result_dict.keys())
    
    # Compute IoUs
    ious = compute_iou(box1, box_list)
    
    # Find the maximum IoU and the corresponding box
    max_iou_index = np.argmax(ious)
    max_iou = ious[max_iou_index]
    max_iou_box = box_list[max_iou_index]
    
    return max_iou, result_dict[max_iou_box],max_iou_index
    # if max_iou > Iou_ther:
    #     return result_dict[max_iou_box]
    # else:
    #     return None

# Function to display the mask with an optional random color
def show_mask(mask, ax, random_color=True):
    if random_color:
        # Generate a random color with RGB components in the range [0, 1]
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        # Default color (a shade of blue)
        color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6])  # RGBA

    h, w = mask.shape[-2:]  # Get the height and width from the mask shape
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)  # Apply the color to the mask
    ax.imshow(mask_image)

# Function to display the bounding box with an optional random color and label
def show_box(box, ax, label=None, random_color=True):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]

    if random_color:
        # Generate a random color for the bounding box (RGB)
        edge_color = np.random.random(3)
    else:
        # Default bounding box color (green)
        edge_color = 'green'

    # Add the bounding box rectangle to the plot
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor=edge_color, facecolor=(0, 0, 0, 0), lw=2))

    if label is not None:
        # Add the label text to the plot near the top-left corner of the bounding box
        ax.text(x0, y0 - 5, label, color=edge_color, fontsize=12, weight='bold', ha='left', va='bottom')


def load_image(image_path):

    image = cv2.imread(image_path)  # 读取的图像以NumPy数组的形式存储在变量image中
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 将图像从BGR颜色空间转换为RGB颜色空间，还原图片色彩（图像处理库所认同的格式）

    return image
def singleMask2rle(mask):
    rle = mask_utils.encode(np.array(mask[:, :, None], order='F', dtype="uint8"))[0]
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


# Function to save the modified annotations back to JSON
def save_annotations_to_json(json_path, data):
    # Write data to JSON file
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)

def draw_class_name(position_name, image_np):
    result_image = Image.fromarray(image_np.astype(np.uint8))
    color = [255,0,0]
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(font_path, 30)  # 设置�~W�~S大�~O为 30
    draw = ImageDraw.Draw(result_image)
    for data in position_name:
        text_position, class_name = data[0],data[1]
        draw.text(text_position, class_name, fill=tuple(color), font=font)

    image_np_with_labels = np.array(result_image)
    return image_np_with_labels


# #联通判断

# def is_disconnected(mask, GT_or_not,area_threshold=3):
#     """
#     Check if a binary mask is disconnected, allowing small disconnections.

#     Args:
#         mask (np.ndarray): The binary mask with values 0 and 255.
#         area_threshold (int): Maximum acceptable area for disconnected regions.

#     Returns:
#         bool: True if the disconnections exceed the threshold, False otherwise.
#     """
#     # Convert 255 to 1 for analysis
#     binary_mask = (mask == 1).astype(np.int32)

#     # Perform connected component labeling
#     labeled_mask, num_features = label(binary_mask)

#     # Get the sizes of all connected regions
#     region_sizes = [(labeled_mask == i).sum() for i in range(1, num_features + 1)]
#     print(region_sizes, GT_or_not)
#     if len(region_sizes) > area_threshold:
#         return False
#     else:

#         return True  # Disconnections are within acceptable limits

def cxcywh_to_xywh(coordinates, img_width, img_height):
    """
    Convert a single bounding box from (cx, cy, w, h) format to (x, y, width, height).
    
    Args:
        coordinates (list or tuple): Bounding box in (cx, cy, w, h) format.
        img_width (int): Width of the image.
        img_height (int): Height of the image.
    
    Returns:
        list: Converted bounding box in (x, y, width, height) format.
    """
    # Ensure input is of length 4
    if len(coordinates) != 4:
        raise ValueError(f"Expected 4 values for coordinates, but got {len(coordinates)}: {coordinates}")

    # Extract cx, cy, w, h
    cx, cy, w, h = coordinates

    # Scale coordinates
    cx *= img_width
    cy *= img_height
    w *= img_width
    h *= img_height

    # Compute x_min (top-left x) and y_min (top-left y)
    x_min = cx - w / 2
    y_min = cy - h / 2

    # Return result as [x, y, w, h]
    return [x_min, y_min, w, h]
def get_crop_image(data, image_np):
    labels = []
    h, w = data["Height"], data["width"]
    mask = np.zeros((h, w), dtype=np.uint8)
    for annotation in data["annotations"]:
        #inference or GT
        if annotation["IOU"] >= 0.8:
            segmentation = annotation["GT"]
            GT_or_not = 1
        else:
            segmentation = annotation["inference"]
            continue
        
        size = segmentation["size"]
        counts = segmentation["counts"]
        class_name = annotation["label"]
        if class_name not in labels:
            labels.append(class_name)
        
        # 创建一个 RLE 格式的 mask
        rle_data = {
            'size': size,
            'counts': counts
        }
        # mask = mask_utils.decode(rle_data)
        coordinates = annotation["coordinates"]
        box = cxcywh_to_xywh(coordinates, w, h)
        # Extract box coordinates
        x, y, width, height = box

        # Convert coordinates to integers (pixel indices)
        x_min = int(round(x))
        y_min = int(round(y))
        x_max = int(round(x + width))
        y_max = int(round(y + height))

        # Draw a white rectangle on the mask
        mask[y_min:y_max, x_min:x_max] = 1
        
        color = [255,255,255]
        # 将 mask 应用到原始图像，mask 为 1 的地方使用随机颜色覆盖
        alpha = np.clip(1, 0, 1)

            # 遍历 RGB 通道，应用颜色和透明度
        for c in range(3):  # 对 RGB 三个通道分别处理
            image_np[:, :, c] = np.where(
                mask == 1,
                (1 - alpha) * image_np[:, :, c] + alpha * color[c],
                image_np[:, :, c]
            )
    result_image = Image.fromarray(image_np.astype(np.uint8))
    result_image.save("crop_image.jpg")
    return labels