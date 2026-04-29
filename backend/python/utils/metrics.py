import numpy as np
from typing import Dict, Tuple, List, Optional
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import warnings


def calculate_sensitivity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    epsilon: float = 1e-7
) -> float:
    """
    计算敏感度（真阳性率）
    
    敏感度 = 真阳性 / (真阳性 + 假阴性)
    表示正确检测出的阳性样本比例
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    
    # 计算敏感度
    sensitivity = tp / (tp + fn + epsilon)
    
    return float(sensitivity)


def calculate_specificity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    epsilon: float = 1e-7
) -> float:
    """
    计算特异性（真阴性率）
    
    特异性 = 真阴性 / (真阴性 + 假阳性)
    表示正确检测出的阴性样本比例
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    
    specificity = tn / (tn + fp + epsilon)
    
    return float(specificity)


def calculate_precision(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    epsilon: float = 1e-7
) -> float:
    """
    计算精确率（阳性预测值）
    
    精确率 = 真阳性 / (真阳性 + 假阳性)
    表示预测为阳性的样本中实际为阳性的比例
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
    
    precision = tp / (tp + fp + epsilon)
    
    return float(precision)


def calculate_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5
) -> float:
    """
    计算准确率
    """
    y_pred_binary = (y_pred >= threshold).astype(int)
    
    accuracy = np.mean(y_true == y_pred_binary)
    
    return float(accuracy)


def calculate_dice(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-7
) -> float:
    """
    计算Dice系数
    
    Dice = 2 * (TP) / (2*TP + FP + FN)
    常用于评估分割任务的重叠度
    """
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    
    intersection = np.logical_and(y_true, y_pred).sum()
    
    dice = (2. * intersection) / (y_true.sum() + y_pred.sum() + epsilon)
    
    return float(dice)


def calculate_iou(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    epsilon: float = 1e-7
) -> float:
    """
    计算IoU（交并比）
    
    IoU = 交集 / 并集
    """
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    
    intersection = np.logical_and(y_true, y_pred).sum()
    union = np.logical_or(y_true, y_pred).sum()
    
    iou = intersection / (union + epsilon)
    
    return float(iou)


def calculate_auc_roc(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    计算AUC-ROC
    """
    # 确保有足够的样本
    if len(np.unique(y_true)) < 2:
        warnings.warn("y_true中缺少正样本或负样本，无法计算AUC")
        return 0.5
    
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc_roc = auc(fpr, tpr)
    
    return float(auc_roc)


def calculate_auc_pr(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> float:
    """
    计算AUC-PR（精确率-召回率曲线下面积）
    对于不平衡数据集，AUC-PR比AUC-ROC更有意义
    """
    if len(np.unique(y_true)) < 2:
        warnings.warn("y_true中缺少正样本或负样本，无法计算AUC-PR")
        return 0.5
    
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    auc_pr = auc(recall, precision)
    
    return float(auc_pr)


def calculate_f1_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    epsilon: float = 1e-7
) -> float:
    """
    计算F1分数（精确率和召回率的调和平均）
    """
    precision = calculate_precision(y_true, y_pred, threshold, epsilon)
    recall = calculate_sensitivity(y_true, y_pred, threshold, epsilon)
    
    f1 = 2 * (precision * recall) / (precision + recall + epsilon)
    
    return float(f1)


def calculate_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float = 0.5,
    prefix: str = ''
) -> Dict[str, float]:
    """
    计算所有常用指标
    
    Returns:
        Dict包含以下指标：
        - accuracy: 准确率
        - sensitivity: 敏感度（召回率）
        - specificity: 特异性
        - precision: 精确率
        - f1: F1分数
        - dice: Dice系数
        - iou: 交并比
        - auc_roc: AUC-ROC
        - auc_pr: AUC-PR
    """
    metrics = {}
    
    # 阈值相关指标
    metrics[f'{prefix}accuracy'] = calculate_accuracy(y_true, y_pred, threshold)
    metrics[f'{prefix}sensitivity'] = calculate_sensitivity(y_true, y_pred, threshold)
    metrics[f'{prefix}specificity'] = calculate_specificity(y_true, y_pred, threshold)
    metrics[f'{prefix}precision'] = calculate_precision(y_true, y_pred, threshold)
    metrics[f'{prefix}f1'] = calculate_f1_score(y_true, y_pred, threshold)
    metrics[f'{prefix}dice'] = calculate_dice(y_true, (y_pred >= threshold).astype(int))
    metrics[f'{prefix}iou'] = calculate_iou(y_true, (y_pred >= threshold).astype(int))
    
    # 阈值无关指标
    metrics[f'{prefix}auc_roc'] = calculate_auc_roc(y_true, y_pred)
    metrics[f'{prefix}auc_pr'] = calculate_auc_pr(y_true, y_pred)
    
    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_sensitivity: float = 0.95,
    epsilon: float = 1e-7
) -> Tuple[float, Dict[str, float]]:
    """
    寻找达到目标敏感度的最优阈值
    
    Args:
        y_true: 真实标签
        y_pred: 预测概率
        target_sensitivity: 目标敏感度（默认95%）
    
    Returns:
        (最优阈值, 该阈值下的指标)
    """
    # 计算ROC曲线
    fpr, tpr, thresholds = roc_curve(y_true, y_pred)
    
    # 找到第一个达到目标敏感度的阈值
    # 注意：thresholds是按降序排列的，tpr也是降序
    optimal_idx = np.argmax(tpr >= target_sensitivity)
    
    if optimal_idx == 0 and tpr[0] < target_sensitivity:
        # 如果没有达到目标敏感度的阈值，选择最接近的
        optimal_idx = np.argmin(np.abs(tpr - target_sensitivity))
    
    optimal_threshold = thresholds[optimal_idx]
    
    # 计算该阈值下的指标
    metrics = calculate_all_metrics(y_true, y_pred, optimal_threshold)
    
    # 确保阈值在[0, 1]范围内
    optimal_threshold = np.clip(optimal_threshold, 0.0, 1.0)
    
    return float(optimal_threshold), metrics


def calculate_nodule_level_metrics(
    true_nodules: List[Dict],
    pred_nodules: List[Dict],
    iou_threshold: float = 0.5
) -> Dict[str, float]:
    """
    计算结节级别的检测指标
    
    Args:
        true_nodules: 真实结节列表，每个结节包含bbox信息
        pred_nodules: 预测结节列表，每个结节包含bbox信息和置信度
        iou_threshold: 判断真阳性的IoU阈值
    
    Returns:
        包含结节级别指标的字典
    """
    if len(true_nodules) == 0:
        return {
            'nodule_precision': 1.0 if len(pred_nodules) == 0 else 0.0,
            'nodule_sensitivity': 1.0,
            'nodule_f1': 1.0 if len(pred_nodules) == 0 else 0.0,
            'false_positives': len(pred_nodules),
            'true_positives': 0,
            'false_negatives': 0
        }
    
    # 按置信度排序预测
    pred_nodules_sorted = sorted(pred_nodules, key=lambda x: x.get('max_confidence', 0.5), reverse=True)
    
    # 标记真实结节是否被匹配
    true_matched = [False] * len(true_nodules)
    pred_matched = [False] * len(pred_nodules_sorted)
    
    # 计算每个预测结节与真实结节的IoU
    for pred_idx, pred in enumerate(pred_nodules_sorted):
        pred_bbox = pred['bbox']
        
        best_iou = 0.0
        best_true_idx = -1
        
        for true_idx, true_nodule in enumerate(true_nodules):
            if true_matched[true_idx]:
                continue
            
            true_bbox = true_nodule['bbox']
            
            # 计算3D IoU
            iou = calculate_3d_iou(pred_bbox, true_bbox)
            
            if iou > best_iou and iou >= iou_threshold:
                best_iou = iou
                best_true_idx = true_idx
        
        if best_true_idx >= 0:
            true_matched[best_true_idx] = True
            pred_matched[pred_idx] = True
    
    # 计算指标
    true_positives = sum(true_matched)
    false_negatives = len(true_nodules) - true_positives
    false_positives = len(pred_nodules_sorted) - sum(pred_matched)
    
    epsilon = 1e-7
    
    precision = true_positives / (true_positives + false_positives + epsilon)
    sensitivity = true_positives / (true_positives + false_negatives + epsilon)
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity + epsilon)
    
    return {
        'nodule_precision': float(precision),
        'nodule_sensitivity': float(sensitivity),
        'nodule_f1': float(f1),
        'true_positives': int(true_positives),
        'false_positives': int(false_positives),
        'false_negatives': int(false_negatives),
        'total_true_nodules': len(true_nodules),
        'total_pred_nodules': len(pred_nodules)
    }


def calculate_3d_iou(bbox1: Dict, bbox2: Dict) -> float:
    """
    计算3D边界框的IoU
    
    bbox格式: {
        'z_min': float, 'y_min': float, 'x_min': float,
        'z_max': float, 'y_max': float, 'x_max': float
    }
    """
    # 计算交集
    z_min = max(bbox1['z_min'], bbox2['z_min'])
    y_min = max(bbox1['y_min'], bbox2['y_min'])
    x_min = max(bbox1['x_min'], bbox2['x_min'])
    
    z_max = min(bbox1['z_max'], bbox2['z_max'])
    y_max = min(bbox1['y_max'], bbox2['y_max'])
    x_max = min(bbox1['x_max'], bbox2['x_max'])
    
    # 检查是否有重叠
    if z_max <= z_min or y_max <= y_min or x_max <= x_min:
        return 0.0
    
    # 计算交集体积
    intersection = (z_max - z_min) * (y_max - y_min) * (x_max - x_min)
    
    # 计算并集体积
    volume1 = (bbox1['z_max'] - bbox1['z_min']) * \
              (bbox1['y_max'] - bbox1['y_min']) * \
              (bbox1['x_max'] - bbox1['x_min'])
    
    volume2 = (bbox2['z_max'] - bbox2['z_min']) * \
              (bbox2['y_max'] - bbox2['y_min']) * \
              (bbox2['x_max'] - bbox2['x_min'])
    
    union = volume1 + volume2 - intersection
    
    return float(intersection / union) if union > 0 else 0.0


def format_metrics_for_report(metrics: Dict[str, float]) -> str:
    """
    将指标格式化为可读字符串
    """
    lines = []
    lines.append("=" * 50)
    lines.append("评估指标")
    lines.append("=" * 50)
    
    # 按类别组织指标
    categories = {
        "分类指标": ['accuracy', 'sensitivity', 'specificity', 'precision', 'f1'],
        "分割指标": ['dice', 'iou'],
        "曲线下面积": ['auc_roc', 'auc_pr'],
        "结节级别指标": ['nodule_precision', 'nodule_sensitivity', 'nodule_f1']
    }
    
    for category, metric_names in categories.items():
        category_metrics = {k: v for k, v in metrics.items() if any(m in k for m in metric_names)}
        if category_metrics:
            lines.append(f"\n{category}:")
            for name, value in category_metrics.items():
                lines.append(f"  {name}: {value:.4f}")
    
    # 计数指标
    count_metrics = {k: v for k, v in metrics.items() 
                     if k in ['true_positives', 'false_positives', 'false_negatives', 
                              'total_true_nodules', 'total_pred_nodules']}
    if count_metrics:
        lines.append("\n计数指标:")
        for name, value in count_metrics.items():
            lines.append(f"  {name}: {int(value)}")
    
    lines.append("=" * 50)
    
    return '\n'.join(lines)
