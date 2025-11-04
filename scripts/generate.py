"""
生成脚本 - 根据类别分布生成平衡数据集
Generation Script for Balanced Dataset
"""
import os
import sys

# 添加父目录到路径以导入模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse
import json

from config import Config
from models.unet import UNet
from models.diffusion import DiffusionModel
from models.condition_encoder import HybridConditionEncoder
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_analyzer import DataAnalyzer
from utils.yolo_utils import YOLOUtils


class Generator:
    """图像生成器"""
    
    def __init__(self, config, checkpoint_path):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
        
        print(f"使用设备: {self.device}")
        
        # 加载类别名称
        self.class_names = config.load_classes()
        
        # 创建模型
        self.condition_encoder = HybridConditionEncoder(
            num_classes=config.NUM_CLASSES,
            condition_dim=config.CONDITION_DIM,
            image_size=config.IMAGE_SIZE,
            use_layout=config.USE_LAYOUT_CONDITION,
            use_class_label=True
        ).to(self.device)
        
        self.unet = UNet(
            image_channels=config.IMAGE_CHANNELS,
            base_channels=config.UNET_CHANNELS[0],
            channel_multipliers=[c // config.UNET_CHANNELS[0] for c in config.UNET_CHANNELS],
            attention_resolutions=config.ATTENTION_RESOLUTIONS,
            num_res_blocks=2,
            time_emb_dim=config.CONDITION_DIM,
            condition_dim=config.CONDITION_DIM,
            num_classes=config.NUM_CLASSES,
            dropout=config.DROPOUT
        ).to(self.device)
        
        self.diffusion = DiffusionModel(
            unet=self.unet,
            num_timesteps=config.TIMESTEPS,
            beta_start=config.BETA_START,
            beta_end=config.BETA_END,
            schedule_type='cosine'
        ).to(self.device)
        
        # 加载检查点
        self.load_checkpoint(checkpoint_path)
        
        # 设置为评估模式
        self.diffusion.eval()
        self.condition_encoder.eval()
        
        print("模型加载完成")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.diffusion.load_state_dict(checkpoint['diffusion_state_dict'])
        self.condition_encoder.load_state_dict(checkpoint['condition_encoder_state_dict'])
        
        # 如果有EMA参数，使用EMA参数
        if 'ema_shadow' in checkpoint:
            print("使用EMA参数")
            for name, param in self.diffusion.named_parameters():
                if name in checkpoint['ema_shadow']:
                    param.data = checkpoint['ema_shadow'][name]
        
        print(f"检查点已加载: {checkpoint_path}")
    
    def create_random_layout(self, class_id, num_defects=None):
        """创建随机布局"""
        H, W = self.config.IMAGE_SIZE, self.config.IMAGE_SIZE
        layout = torch.zeros(1, self.config.NUM_CLASSES + 1, H, W)
        layout[:, 0, :, :] = 1.0
        
        if num_defects is None:
            num_defects = np.random.randint(1, 4)
        
        annotations = []
        
        for i in range(num_defects):
            if i == 0 or np.random.rand() < 0.7:
                curr_class = class_id
            else:
                curr_class = np.random.randint(0, self.config.NUM_CLASSES)
            
            center_x = np.random.uniform(0.2, 0.8)
            center_y = np.random.uniform(0.2, 0.8)
            width = np.random.uniform(0.1, 0.4)
            height = np.random.uniform(0.1, 0.4)
            
            cx_px = int(center_x * W)
            cy_px = int(center_y * H)
            w_px = int(width * W)
            h_px = int(height * H)
            
            x1 = max(0, cx_px - w_px // 2)
            y1 = max(0, cy_px - h_px // 2)
            x2 = min(W, cx_px + w_px // 2)
            y2 = min(H, cy_px + h_px // 2)
            
            layout[:, curr_class + 1, y1:y2, x1:x2] = 1.0
            layout[:, 0, y1:y2, x1:x2] = 0.0
            
            annotations.append({
                'class_id': curr_class,
                'bbox': [center_x, center_y, width, height]
            })
        
        return layout, annotations
    
    @torch.no_grad()
    def generate_batch(self, class_ids, batch_size=None):
        """生成一批图像"""
        if batch_size is None:
            batch_size = len(class_ids)
        
        layouts = []
        annotations_list = []
        
        for class_id in class_ids:
            layout, annotations = self.create_random_layout(class_id)
            layouts.append(layout)
            annotations_list.append(annotations)
        
        layouts = torch.cat(layouts, dim=0).to(self.device)
        class_labels = torch.tensor(class_ids, dtype=torch.long, device=self.device)
        
        condition = self.condition_encoder(
            layout_map=layouts,
            class_label=class_labels
        )
        
        shape = (batch_size, self.config.IMAGE_CHANNELS, 
                self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
        
        images = self.diffusion.ddim_sample(
            shape=shape,
            condition=condition,
            steps=self.config.SAMPLING_STEPS,
            eta=0.0,
            progress=False
        )
        
        images = (images + 1) / 2
        images = torch.clamp(images, 0, 1)
        
        return images, annotations_list
    
    def generate_balanced_dataset(self, generation_targets, save_dir=None):
        """生成平衡数据集"""
        if save_dir is None:
            save_dir = self.config.OUTPUT_DIR
        
        images_dir = os.path.join(save_dir, 'images')
        labels_dir = os.path.join(save_dir, 'labels')
        os.makedirs(images_dir, exist_ok=True)
        os.makedirs(labels_dir, exist_ok=True)
        
        print("="*60)
        print("开始生成平衡数据集")
        print("="*60)
        
        total_to_generate = sum(generation_targets.values())
        generated_count = {class_id: 0 for class_id in range(self.config.NUM_CLASSES)}
        
        generation_queue = []
        for class_id, count in generation_targets.items():
            generation_queue.extend([class_id] * count)
        
        np.random.shuffle(generation_queue)
        
        batch_size = self.config.BATCH_SIZE
        num_batches = (len(generation_queue) + batch_size - 1) // batch_size
        
        progress_bar = tqdm(range(num_batches), desc="生成图像")
        
        for batch_idx in progress_bar:
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(generation_queue))
            batch_class_ids = generation_queue[start_idx:end_idx]
            
            images, annotations_list = self.generate_batch(batch_class_ids)
            
            for i, (image, annotations, class_id) in enumerate(
                zip(images, annotations_list, batch_class_ids)
            ):
                class_name = self.class_names[class_id]
                count = generated_count[class_id]
                filename = f"generated_{class_name}_{count:04d}"
                
                image_np = (image.cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
                image_pil = Image.fromarray(image_np)
                image_path = os.path.join(images_dir, f"{filename}.png")
                image_pil.save(image_path)
                
                label_path = os.path.join(labels_dir, f"{filename}.txt")
                YOLOUtils.write_yolo_label(label_path, annotations)
                
                generated_count[class_id] += 1
            
            progress_bar.set_postfix({
                'total': sum(generated_count.values()),
                'target': total_to_generate
            })
        
        print("\n生成完成!")
        print("="*60)
        print("生成统计:")
        for class_id in range(self.config.NUM_CLASSES):
            class_name = self.class_names[class_id]
            count = generated_count[class_id]
            print(f"  {class_name}: {count} 张图像")
        print(f"  总计: {sum(generated_count.values())} 张图像")
        print("="*60)
        
        metadata = {
            'generation_targets': generation_targets,
            'generated_count': generated_count,
            'total_generated': sum(generated_count.values()),
            'class_names': self.class_names
        }
        
        metadata_path = os.path.join(save_dir, 'generation_metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"元数据已保存: {metadata_path}")
        
        return metadata


def main():
    parser = argparse.ArgumentParser(description='生成平衡数据集')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--output_dir', type=str, default=None, help='输出目录')
    parser.add_argument('--analyze', action='store_true', help='先分析原始数据集')
    parser.add_argument('--min_samples', type=int, default=None, help='每个类别最少样本数')
    parser.add_argument('--balance_ratio', type=float, default=None, help='目标平衡比例')
    args = parser.parse_args()
    
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    
    if args.analyze or not os.path.exists('data_statistics.json'):
        print("分析原始数据集...")
        analyzer = DataAnalyzer(
            images_dir=Config.IMAGES_DIR,
            labels_dir=Config.LABELS_DIR,
            classes_file=Config.CLASSES_FILE
        )
        analyzer.analyze()
        analyzer.save_statistics()
        analyzer.visualize_distribution()
    else:
        analyzer = DataAnalyzer(
            images_dir=Config.IMAGES_DIR,
            labels_dir=Config.LABELS_DIR,
            classes_file=Config.CLASSES_FILE
        )
        analyzer.analyze()
    
    min_samples = args.min_samples if args.min_samples else Config.MIN_SAMPLES_PER_CLASS
    balance_ratio = args.balance_ratio if args.balance_ratio else Config.TARGET_BALANCE_RATIO
    
    generation_targets = analyzer.calculate_generation_targets(
        strategy=Config.BALANCE_STRATEGY,
        min_samples=min_samples,
        balance_ratio=balance_ratio
    )
    
    generator = Generator(Config, args.checkpoint)
    
    output_dir = args.output_dir if args.output_dir else Config.OUTPUT_DIR
    generator.generate_balanced_dataset(generation_targets, save_dir=output_dir)
    
    print("\n数据生成完成!")
    print(f"生成的图像和标注保存在: {output_dir}")


if __name__ == "__main__":
    main()


