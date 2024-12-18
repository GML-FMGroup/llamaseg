import torch

def calculate_iou(gt_mask, pred_mask):
    intersection = torch.logical_and(gt_mask, pred_mask).sum()
    union = torch.logical_or(gt_mask, pred_mask).sum()
    if union == 0:  # 处理空掩码的情况
        return 0
    return intersection / union

def calculate_giou(gt_mask, pred_mask):
    iou = calculate_iou(gt_mask, pred_mask)
    # 最小外接矩形的面积，这里用掩码的总面积近似
    enclosing_area = gt_mask.numel() + pred_mask.numel() - (torch.logical_and(gt_mask, pred_mask).sum())
    if enclosing_area == 0:
        return iou  # 如果两个掩码都是空的，则返回iou
    giou = iou - (enclosing_area - (torch.logical_or(gt_mask, pred_mask).sum())) / enclosing_area
    return giou

def calculate_ciou(gt_mask, pred_mask):
    iou = calculate_iou(gt_mask, pred_mask)
    if iou == 0: # 处理没有重叠的情况
        return -1

    # 计算中心点
    gt_indices = torch.nonzero(gt_mask)
    pred_indices = torch.nonzero(pred_mask)

    if gt_indices.numel() == 0 or pred_indices.numel() == 0: # 处理空掩码的情况
        return iou

    gt_center = gt_indices.float().mean(dim=0)
    pred_center = pred_indices.float().mean(dim=0)

    # 中心点距离
    distance = torch.norm(gt_center - pred_center)

    # 最小外接矩形的对角线长度
    min_row = min(gt_indices[:, 0].min(), pred_indices[:, 0].min())
    min_col = min(gt_indices[:, 1].min(), pred_indices[:, 1].min())
    max_row = max(gt_indices[:, 0].max(), pred_indices[:, 0].max())
    max_col = max(gt_indices[:, 1].max(), pred_indices[:, 1].max())
    diagonal_length = torch.norm(torch.tensor([max_row - min_row, max_col - min_col], dtype=torch.float32))

    if diagonal_length == 0: # 处理掩码大小为0的情况
        return iou

    # 计算 v 和 alpha (这里简化了长宽比的计算，因为掩码不一定是矩形)
    v = 0 # 在分割中，v通常设为0
    alpha = v / (1 - iou + v) if (1 - iou + v) != 0 else 0

    ciou = iou - (distance**2 / diagonal_length**2 + alpha * v)
    return ciou

# 示例用法
gt_mask = torch.tensor([[1, 1, 0], [1, 0, 0], [0, 0, 0]])
pred_mask = torch.tensor([[1, 0, 0], [1, 1, 0], [0, 0, 0]])

iou = calculate_iou(gt_mask, pred_mask)
giou = calculate_giou(gt_mask, pred_mask)
ciou = calculate_ciou(gt_mask, pred_mask)

print(f"IoU: {iou.item()}")
print(f"GIoU: {giou.item()}")
print(f"CIoU: {ciou.item()}")