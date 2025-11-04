"""
数据集加载模块
Dataset Loading Module
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import numpy as np
from utils.yolo_utils import YOLOUtils
from config import Config


class TunnelDefectDataset(Dataset):
    """隧道缺陷数据集"""
    
    def __init__(self, images_dir, labels_dir, classes_file, 
                 image_size=512, augment=True, return_layout=True):
        """
        Args:
            images_dir: 图像目录
            labels_dir: 标签目录
            classes_file: 类别文件
            image_size: 图像尺寸
            augment: 是否数据增强
            return_layout: 是否返回布局图
        """
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.image_size = image_size
        self.augment = augment
        self.return_layout = return_layout
        
        # 加载类别
        with open(classes_file, 'r', encoding='utf-8') as f:
            self.class_names = [line.strip() for line in f if line.strip()]
        self.num_classes = len(self.class_names)
        
        # 获取所有图像文件
        self.image_files = []
        for img_file in os.listdir(images_dir):
            if img_file.endswith(('.png', '.jpg', '.jpeg')):
                # 检查是否有对应的标签文件
                label_file = img_file + '.txt'
                label_path = os.path.join(labels_dir, label_file)
                
                # 也尝试不带后缀的
                if not os.path.exists(label_path):
                    base_name = os.path.splitext(img_file)[0]
                    label_file = base_name + '.txt'
                    label_path = os.path.join(labels_dir, label_file)
                
                if os.path.exists(label_path):
                    self.image_files.append(img_file)
        
        print(f"加载了 {len(self.image_files)} 张图像")
        
        # 图像变换
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # 数据增强
        if augment:
            self.aug_transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.3),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                T.RandomRotation(10),
            ])
        else:
            self.aug_transform = None
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        # 加载图像
        img_file = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_file)
        image = Image.open(img_path).convert('RGB')
        
        # 获取原始尺寸
        orig_w, orig_h = image.size
        
        # 加载标注
        label_file = img_file + '.txt'
        label_path = os.path.join(self.labels_dir, label_file)
        
        if not os.path.exists(label_path):
            base_name = os.path.splitext(img_file)[0]
            label_file = base_name + '.txt'
            label_path = os.path.join(self.labels_dir, label_file)
        
        annotations = YOLOUtils.read_yolo_label(label_path)
        
        # 数据增强（如果启用）
        if self.aug_transform is not None:
            # 这里简化处理，只对图像做增强
            # 更复杂的增强需要同步变换标注
            image = self.aug_transform(image)
        
        # Resize和标准化
        image = self.transform(image)
        
        # 创建布局图
        if self.return_layout:
            layout = YOLOUtils.create_layout_map(
                annotations, 
                (self.image_size, self.image_size), 
                self.num_classes
            )
        else:
            layout = None
        
        # 提取类别标签（使用第一个标注的类别，如果有多个可以改进）
        if annotations:
            primary_class = annotations[0]['class_id']
        else:
            primary_class = 0  # 背景类
        
        result = {
            'image': image,
            'annotations': annotations,
            'class_label': torch.tensor(primary_class, dtype=torch.long),
            'filename': img_file
        }
        
        if layout is not None:
            result['layout'] = layout
        
        return result


def collate_fn(batch):
    """自定义批处理函数"""
    images = torch.stack([item['image'] for item in batch])
    class_labels = torch.stack([item['class_label'] for item in batch])
    
    result = {
        'image': images,
        'class_label': class_labels,
        'annotations': [item['annotations'] for item in batch],
        'filename': [item['filename'] for item in batch]
    }
    
    if 'layout' in batch[0]:
        layouts = torch.stack([item['layout'] for item in batch])
        result['layout'] = layouts
    
    return result


def create_dataloader(images_dir, labels_dir, classes_file, 
                     batch_size, image_size, augment=True, 
                     num_workers=4, shuffle=True):
    """创建数据加载器"""
    dataset = TunnelDefectDataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        classes_file=classes_file,
        image_size=image_size,
        augment=augment,
        return_layout=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True
    )
    
    return dataloader


if __name__ == "__main__":
    # 测试数据加载
    dataloader = create_dataloader(
        images_dir=Config.IMAGES_DIR,
        labels_dir=Config.LABELS_DIR,
        classes_file=Config.CLASSES_FILE,
        batch_size=4,
        image_size=Config.IMAGE_SIZE,
        augment=True,
        num_workers=0
    )
    
    print(f"数据加载器创建成功，共 {len(dataloader)} 个批次")
    
    # 测试一个批次
    for batch in dataloader:
        print("\n批次信息:")
        print(f"  图像形状: {batch['image'].shape}")
        print(f"  布局形状: {batch['layout'].shape}")
        print(f"  类别标签: {batch['class_label']}")
        print(f"  文件名: {batch['filename'][:2]}")
        break

