"""
数据统计分析模块
Data Statistics and Analysis Module
"""
import os
import sys

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import Counter, defaultdict
import json
import numpy as np
import matplotlib.pyplot as plt
from utils.yolo_utils import YOLOUtils
from config import Config


class DataAnalyzer:
    """数据统计分析器"""
    
    def __init__(self, images_dir, labels_dir, classes_file):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.classes_file = classes_file
        
        # 加载类别名称
        self.class_names = self._load_classes()
        self.num_classes = len(self.class_names)
        
        # 统计信息
        self.class_counts = Counter()
        self.class_bbox_stats = defaultdict(list)
        self.total_images = 0
        self.total_annotations = 0
        
    def _load_classes(self):
        """加载类别名称"""
        with open(self.classes_file, 'r', encoding='utf-8') as f:
            classes = [line.strip() for line in f if line.strip()]
        return classes
    
    def analyze(self):
        """分析数据集"""
        print("="*60)
        print("开始分析数据集...")
        print("="*60)
        
        # 遍历所有标注文件
        for label_file in os.listdir(self.labels_dir):
            if not label_file.endswith('.txt') or label_file == 'classes.txt':
                continue
            
            label_path = os.path.join(self.labels_dir, label_file)
            annotations = YOLOUtils.read_yolo_label(label_path)
            
            if annotations:
                self.total_images += 1
                self.total_annotations += len(annotations)
                
                for ann in annotations:
                    class_id = ann['class_id']
                    bbox = ann['bbox']
                    
                    self.class_counts[class_id] += 1
                    self.class_bbox_stats[class_id].append({
                        'width': bbox[2],
                        'height': bbox[3],
                        'area': bbox[2] * bbox[3]
                    })
        
        self._print_statistics()
        return self._get_statistics_dict()
    
    def _print_statistics(self):
        """打印统计信息"""
        print(f"\n数据集统计信息:")
        print(f"  - 总图像数: {self.total_images}")
        print(f"  - 总标注数: {self.total_annotations}")
        print(f"  - 平均每张图像标注数: {self.total_annotations / max(self.total_images, 1):.2f}")
        
        print(f"\n类别分布:")
        print(f"{'类别ID':<10} {'类别名称':<10} {'数量':<10} {'占比':<10} {'平均尺寸(W×H)':<20}")
        print("-" * 60)
        
        for class_id in range(self.num_classes):
            count = self.class_counts.get(class_id, 0)
            percentage = (count / self.total_annotations * 100) if self.total_annotations > 0 else 0
            
            if class_id in self.class_bbox_stats:
                avg_width = np.mean([s['width'] for s in self.class_bbox_stats[class_id]])
                avg_height = np.mean([s['height'] for s in self.class_bbox_stats[class_id]])
                size_str = f"{avg_width:.3f} × {avg_height:.3f}"
            else:
                size_str = "N/A"
            
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else "Unknown"
            print(f"{class_id:<10} {class_name:<10} {count:<10} {percentage:<9.2f}% {size_str:<20}")
        
        print("-" * 60)
    
    def _get_statistics_dict(self):
        """获取统计信息字典"""
        stats = {
            'total_images': self.total_images,
            'total_annotations': self.total_annotations,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'class_counts': dict(self.class_counts),
            'class_distribution': {}
        }
        
        for class_id in range(self.num_classes):
            count = self.class_counts.get(class_id, 0)
            stats['class_distribution'][class_id] = {
                'count': count,
                'percentage': (count / self.total_annotations * 100) if self.total_annotations > 0 else 0
            }
        
        return stats
    
    def calculate_generation_targets(self, strategy='inverse_frequency', 
                                    min_samples=100, balance_ratio=0.8):
        """计算每个类别需要生成的样本数量"""
        print(f"\n计算生成目标 (策略: {strategy})...")
        
        max_count = max(self.class_counts.values()) if self.class_counts else 0
        target_count = max(int(max_count * balance_ratio), min_samples)
        
        generation_targets = {}
        
        for class_id in range(self.num_classes):
            current_count = self.class_counts.get(class_id, 0)
            
            if strategy == 'inverse_frequency':
                if current_count < target_count:
                    generation_targets[class_id] = target_count - current_count
                else:
                    generation_targets[class_id] = 0
            elif strategy == 'uniform':
                generation_targets[class_id] = max(0, target_count - current_count)
                
        print(f"\n生成目标:")
        print(f"{'类别ID':<10} {'类别名称':<10} {'当前数量':<12} {'目标数量':<12} {'需生成':<10}")
        print("-" * 60)
        
        total_to_generate = 0
        for class_id in range(self.num_classes):
            current = self.class_counts.get(class_id, 0)
            target = current + generation_targets.get(class_id, 0)
            to_gen = generation_targets.get(class_id, 0)
            total_to_generate += to_gen
            
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else "Unknown"
            print(f"{class_id:<10} {class_name:<10} {current:<12} {target:<12} {to_gen:<10}")
        
        print("-" * 60)
        print(f"总共需要生成: {total_to_generate} 个样本")
        
        return generation_targets
    
    def save_statistics(self, save_path='data_statistics.json'):
        """保存统计信息到JSON文件"""
        stats = self._get_statistics_dict()
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print(f"\n统计信息已保存到: {save_path}")
    
    def visualize_distribution(self, save_path='class_distribution.png'):
        """可视化类别分布"""
        class_ids = list(range(self.num_classes))
        counts = [self.class_counts.get(i, 0) for i in class_ids]
        labels = [self.class_names[i] if i < len(self.class_names) else f"Class_{i}" 
                 for i in class_ids]
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        colors = plt.cm.Set3(np.linspace(0, 1, self.num_classes))
        plt.bar(labels, counts, color=colors)
        plt.xlabel('类别', fontsize=12)
        plt.ylabel('数量', fontsize=12)
        plt.title('类别分布', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45)
        plt.grid(axis='y', alpha=0.3)
        
        plt.subplot(1, 2, 2)
        non_zero_counts = [(label, count) for label, count in zip(labels, counts) if count > 0]
        if non_zero_counts:
            nz_labels, nz_counts = zip(*non_zero_counts)
            plt.pie(nz_counts, labels=nz_labels, autopct='%1.1f%%', colors=colors)
            plt.title('类别占比', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"类别分布图已保存到: {save_path}")
        plt.close()


if __name__ == "__main__":
    analyzer = DataAnalyzer(
        images_dir=Config.IMAGES_DIR,
        labels_dir=Config.LABELS_DIR,
        classes_file=Config.CLASSES_FILE
    )
    
    stats = analyzer.analyze()
    targets = analyzer.calculate_generation_targets(
        strategy=Config.BALANCE_STRATEGY,
        min_samples=Config.MIN_SAMPLES_PER_CLASS,
        balance_ratio=Config.TARGET_BALANCE_RATIO
    )
    
    analyzer.save_statistics()
    analyzer.visualize_distribution()

