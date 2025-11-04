"""
条件编码器 - 将YOLO布局转换为条件向量
Condition Encoder for Layout-to-Image Generation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayoutEncoder(nn.Module):
    """
    布局编码器：将YOLO格式的布局图编码为条件向量
    创新点：使用多尺度特征提取 + 空间注意力
    """
    
    def __init__(self, num_classes, condition_dim=256, image_size=512):
        super().__init__()
        
        self.num_classes = num_classes
        self.condition_dim = condition_dim
        self.image_size = image_size
        
        # 布局通道数：num_classes + 1 (background)
        layout_channels = num_classes + 1
        
        # 多尺度编码器
        self.encoder = nn.ModuleList([
            # Scale 1: 原始分辨率
            nn.Sequential(
                nn.Conv2d(layout_channels, 64, 7, padding=3),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True)
            ),
            # Scale 2: 1/2分辨率
            nn.Sequential(
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True)
            ),
            # Scale 3: 1/4分辨率
            nn.Sequential(
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True)
            ),
            # Scale 4: 1/8分辨率
            nn.Sequential(
                nn.MaxPool2d(2),
                nn.Conv2d(256, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
                nn.Conv2d(512, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True)
            )
        ])
        
        # 空间注意力模块
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(512, 256, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, 1),
            nn.Sigmoid()
        )
        
        # 全局平均池化 + MLP
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(512, condition_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(condition_dim * 2, condition_dim)
        )
        
        # 类别统计编码器（统计每个类别的数量和位置）
        self.class_stat_encoder = nn.Sequential(
            nn.Linear(num_classes * 3, 128),  # 每个类别3个特征：count, avg_x, avg_y
            nn.ReLU(inplace=True),
            nn.Linear(128, condition_dim // 2)
        )
    
    def forward(self, layout_map):
        """
        Args:
            layout_map: [B, num_classes+1, H, W] - 布局掩码图
            
        Returns:
            condition_vector: [B, condition_dim] - 条件向量
        """
        B = layout_map.shape[0]
        
        # 多尺度特征提取
        x = layout_map
        for encoder_layer in self.encoder:
            x = encoder_layer(x)
        
        # 空间注意力
        attn_map = self.spatial_attention(x)
        x = x * attn_map
        
        # 全局池化 + MLP
        global_features = self.global_pool(x).view(B, -1)
        condition_vector = self.mlp(global_features)
        
        # 类别统计特征
        class_stats = self._compute_class_statistics(layout_map)
        class_features = self.class_stat_encoder(class_stats)
        
        # 融合全局特征和类别统计特征
        condition_vector = torch.cat([
            condition_vector[:, :self.condition_dim // 2],
            class_features
        ], dim=1)
        
        return condition_vector
    
    def _compute_class_statistics(self, layout_map):
        """
        计算每个类别的统计特征
        
        Args:
            layout_map: [B, num_classes+1, H, W]
            
        Returns:
            stats: [B, num_classes * 3] - [count, avg_x, avg_y] for each class
        """
        B, C, H, W = layout_map.shape
        stats_list = []
        
        # 跳过背景通道
        for class_idx in range(1, C):
            class_mask = layout_map[:, class_idx, :, :]  # [B, H, W]
            
            # 计数
            count = class_mask.sum(dim=[1, 2]) / (H * W)  # [B]
            
            # 计算中心位置
            if count.sum() > 0:
                y_coords = torch.arange(H, device=layout_map.device).view(1, H, 1).float() / H
                x_coords = torch.arange(W, device=layout_map.device).view(1, 1, W).float() / W
                
                # 加权平均位置
                total_mass = class_mask.sum(dim=[1, 2]).clamp(min=1e-6)
                avg_y = (class_mask * y_coords).sum(dim=[1, 2]) / total_mass  # [B]
                avg_x = (class_mask * x_coords).sum(dim=[1, 2]) / total_mass  # [B]
            else:
                avg_y = torch.zeros(B, device=layout_map.device)
                avg_x = torch.zeros(B, device=layout_map.device)
            
            stats_list.extend([count, avg_x, avg_y])
        
        # 堆叠所有统计特征
        stats = torch.stack(stats_list, dim=1)  # [B, num_classes * 3]
        
        return stats


class HybridConditionEncoder(nn.Module):
    """
    混合条件编码器：结合布局信息和类别标签
    """
    
    def __init__(self, num_classes, condition_dim=256, image_size=512, 
                 use_layout=True, use_class_label=True):
        super().__init__()
        
        self.use_layout = use_layout
        self.use_class_label = use_class_label
        self.condition_dim = condition_dim
        
        # 布局编码器
        if use_layout:
            self.layout_encoder = LayoutEncoder(num_classes, condition_dim, image_size)
        
        # 类别标签嵌入
        if use_class_label:
            self.class_embedding = nn.Embedding(num_classes, condition_dim)
        
        # 融合层
        if use_layout and use_class_label:
            self.fusion = nn.Sequential(
                nn.Linear(condition_dim * 2, condition_dim * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(condition_dim * 2, condition_dim)
            )
    
    def forward(self, layout_map=None, class_label=None):
        """
        Args:
            layout_map: [B, num_classes+1, H, W] - 布局图（可选）
            class_label: [B] - 类别标签（可选）
            
        Returns:
            condition: [B, condition_dim] - 条件向量
        """
        features = []
        
        if self.use_layout and layout_map is not None:
            layout_features = self.layout_encoder(layout_map)
            features.append(layout_features)
        
        if self.use_class_label and class_label is not None:
            class_features = self.class_embedding(class_label)
            features.append(class_features)
        
        if len(features) == 0:
            raise ValueError("至少需要提供layout_map或class_label之一")
        elif len(features) == 1:
            return features[0]
        else:
            # 融合多个条件
            combined = torch.cat(features, dim=1)
            return self.fusion(combined)

