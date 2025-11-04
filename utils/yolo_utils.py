"""
YOLO格式处理工具
YOLO Format Processing Utilities
"""
import os
import numpy as np
from PIL import Image, ImageDraw
import torch


class YOLOUtils:
    """YOLO格式处理工具类"""
    
    @staticmethod
    def read_yolo_label(label_path):
        """
        读取YOLO格式标注文件
        
        Args:
            label_path: 标注文件路径
            
        Returns:
            list of dict: [{'class_id': int, 'bbox': [x_center, y_center, w, h]}, ...]
        """
        annotations = []
        if not os.path.exists(label_path):
            return annotations
            
        with open(label_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    annotations.append({
                        'class_id': int(parts[0]),
                        'bbox': [float(x) for x in parts[1:5]]
                    })
        return annotations
    
    @staticmethod
    def write_yolo_label(label_path, annotations):
        """
        写入YOLO格式标注文件
        
        Args:
            label_path: 标注文件路径
            annotations: 标注列表
        """
        with open(label_path, 'w') as f:
            for ann in annotations:
                class_id = ann['class_id']
                bbox = ann['bbox']
                f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
    
    @staticmethod
    def create_layout_map(annotations, image_size, num_classes):
        """
        根据YOLO标注创建布局图（用于条件生成）
        
        Args:
            annotations: 标注列表
            image_size: 图像尺寸 (H, W)
            num_classes: 类别数量
            
        Returns:
            torch.Tensor: shape [num_classes+1, H, W]，每个通道表示一个类别的掩码
        """
        H, W = image_size
        layout = torch.zeros(num_classes + 1, H, W)  # +1 for background
        
        # 背景通道初始化为1
        layout[0, :, :] = 1.0
        
        for ann in annotations:
            class_id = ann['class_id']
            x_center, y_center, width, height = ann['bbox']
            
            # 转换为像素坐标
            x_center_px = int(x_center * W)
            y_center_px = int(y_center * H)
            width_px = int(width * W)
            height_px = int(height * H)
            
            # 计算边界框
            x1 = max(0, x_center_px - width_px // 2)
            y1 = max(0, y_center_px - height_px // 2)
            x2 = min(W, x_center_px + width_px // 2)
            y2 = min(H, y_center_px + height_px // 2)
            
            # 在对应类别通道设置掩码
            if class_id < num_classes:
                layout[class_id + 1, y1:y2, x1:x2] = 1.0
                layout[0, y1:y2, x1:x2] = 0.0  # 从背景中移除
        
        return layout
    
    @staticmethod
    def visualize_annotations(image, annotations, class_names=None, save_path=None):
        """
        可视化标注
        
        Args:
            image: PIL Image或numpy array
            annotations: 标注列表
            class_names: 类别名称列表
            save_path: 保存路径（可选）
        """
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        draw = ImageDraw.Draw(image)
        W, H = image.size
        
        colors = [
            '#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', 
            '#98D8C8', '#F7DC6F', '#BB8FCE', '#85C1E2'
        ]
        
        for ann in annotations:
            class_id = ann['class_id']
            x_center, y_center, width, height = ann['bbox']
            
            # 转换为像素坐标
            x1 = int((x_center - width / 2) * W)
            y1 = int((y_center - height / 2) * H)
            x2 = int((x_center + width / 2) * W)
            y2 = int((y_center + height / 2) * H)
            
            # 绘制边界框
            color = colors[class_id % len(colors)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
            
            # 绘制类别标签
            if class_names and class_id < len(class_names):
                label = class_names[class_id]
                draw.text((x1, y1 - 10), label, fill=color)
        
        if save_path:
            image.save(save_path)
        
        return image
    
    @staticmethod
    def augment_annotations(annotations, image_size, flip_horizontal=False, 
                          flip_vertical=False, scale_factor=1.0, 
                          shift_x=0.0, shift_y=0.0):
        """
        数据增强时同步变换标注
        
        Args:
            annotations: 原始标注
            image_size: 图像尺寸 (H, W)
            flip_horizontal: 是否水平翻转
            flip_vertical: 是否垂直翻转
            scale_factor: 缩放因子
            shift_x, shift_y: 平移量（归一化坐标）
            
        Returns:
            list: 变换后的标注
        """
        new_annotations = []
        
        for ann in annotations:
            class_id = ann['class_id']
            x_center, y_center, width, height = ann['bbox']
            
            # 翻转
            if flip_horizontal:
                x_center = 1.0 - x_center
            if flip_vertical:
                y_center = 1.0 - y_center
            
            # 缩放
            width *= scale_factor
            height *= scale_factor
            
            # 平移
            x_center += shift_x
            y_center += shift_y
            
            # 确保在有效范围内
            x_center = np.clip(x_center, 0, 1)
            y_center = np.clip(y_center, 0, 1)
            width = np.clip(width, 0, 1)
            height = np.clip(height, 0, 1)
            
            new_annotations.append({
                'class_id': class_id,
                'bbox': [x_center, y_center, width, height]
            })
        
        return new_annotations

