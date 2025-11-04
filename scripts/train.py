"""
训练脚本 - 条件扩散模型训练
Training Script for Conditional Diffusion Model
"""
import os
import sys

# 添加父目录到路径以导入模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import argparse
from PIL import Image

from config import Config
from models.unet import UNet
from models.diffusion import DiffusionModel
from models.condition_encoder import HybridConditionEncoder
from dataset import create_dataloader
from utils.yolo_utils import YOLOUtils


class EMA:
    """指数移动平均"""
    
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class Trainer:
    """训练器"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
        
        print(f"使用设备: {self.device}")
        
        # 创建目录
        config.create_dirs()
        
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
        
        # 优化器
        params = list(self.diffusion.parameters()) + list(self.condition_encoder.parameters())
        self.optimizer = optim.AdamW(
            params,
            lr=config.LEARNING_RATE,
            betas=config.ADAM_BETAS,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # 学习率调度器
        if config.LR_SCHEDULER == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.NUM_EPOCHS
            )
        else:
            self.scheduler = None
        
        # EMA
        if config.USE_EMA:
            self.ema = EMA(self.diffusion, decay=config.EMA_DECAY)
        else:
            self.ema = None
        
        # 数据加载器
        self.dataloader = create_dataloader(
            images_dir=config.IMAGES_DIR,
            labels_dir=config.LABELS_DIR,
            classes_file=config.CLASSES_FILE,
            batch_size=config.BATCH_SIZE,
            image_size=config.IMAGE_SIZE,
            augment=True,
            num_workers=config.NUM_WORKERS,
            shuffle=True
        )
        
        # TensorBoard
        self.writer = SummaryWriter(config.LOGS_DIR)
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        
        print(f"模型参数量: {self._count_parameters():.2f}M")
    
    def _count_parameters(self):
        """计算模型参数量"""
        total = sum(p.numel() for p in self.diffusion.parameters()) + \
                sum(p.numel() for p in self.condition_encoder.parameters())
        return total / 1e6
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.diffusion.train()
        self.condition_encoder.train()
        
        epoch_loss = 0.0
        progress_bar = tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # 数据移到设备
            images = batch['image'].to(self.device)
            layouts = batch['layout'].to(self.device)
            class_labels = batch['class_label'].to(self.device)
            
            # 编码条件
            condition = self.condition_encoder(
                layout_map=layouts if self.config.USE_LAYOUT_CONDITION else None,
                class_label=class_labels
            )
            
            # 前向传播
            loss = self.diffusion(images, condition)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                list(self.diffusion.parameters()) + list(self.condition_encoder.parameters()),
                max_norm=1.0
            )
            
            self.optimizer.step()
            
            # EMA更新
            if self.ema is not None:
                self.ema.update()
            
            # 记录
            epoch_loss += loss.item()
            self.global_step += 1
            
            # 更新进度条
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # TensorBoard记录
            if self.global_step % self.config.LOG_INTERVAL == 0:
                self.writer.add_scalar('Loss/train', loss.item(), self.global_step)
                self.writer.add_scalar('Learning_Rate', 
                                     self.optimizer.param_groups[0]['lr'], 
                                     self.global_step)
        
        avg_loss = epoch_loss / len(self.dataloader)
        return avg_loss
    
    @torch.no_grad()
    def sample_images(self, num_samples=8):
        """生成样本图像"""
        self.diffusion.eval()
        self.condition_encoder.eval()
        
        # 应用EMA
        if self.ema is not None:
            self.ema.apply_shadow()
        
        # 为每个类别生成一个样本
        samples_per_class = max(1, num_samples // self.config.NUM_CLASSES)
        all_samples = []
        
        for class_id in range(min(self.config.NUM_CLASSES, num_samples)):
            # 创建简单的布局（中心位置的缺陷）
            layout = torch.zeros(samples_per_class, self.config.NUM_CLASSES + 1, 
                               self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
            
            # 背景
            layout[:, 0, :, :] = 1.0
            
            # 中心缺陷
            h, w = self.config.IMAGE_SIZE, self.config.IMAGE_SIZE
            cy, cx = h // 2, w // 2
            size = h // 4
            layout[:, class_id + 1, cy-size:cy+size, cx-size:cx+size] = 1.0
            layout[:, 0, cy-size:cy+size, cx-size:cx+size] = 0.0
            
            layout = layout.to(self.device)
            class_labels = torch.full((samples_per_class,), class_id, 
                                    dtype=torch.long, device=self.device)
            
            # 编码条件
            condition = self.condition_encoder(
                layout_map=layout,
                class_label=class_labels
            )
            
            # 采样
            shape = (samples_per_class, self.config.IMAGE_CHANNELS, 
                    self.config.IMAGE_SIZE, self.config.IMAGE_SIZE)
            
            samples = self.diffusion.ddim_sample(
                shape=shape,
                condition=condition,
                steps=self.config.SAMPLING_STEPS,
                eta=0.0,
                progress=False
            )
            
            all_samples.append(samples)
        
        # 恢复模型参数
        if self.ema is not None:
            self.ema.restore()
        
        all_samples = torch.cat(all_samples, dim=0)
        
        # 反归一化
        all_samples = (all_samples + 1) / 2
        all_samples = torch.clamp(all_samples, 0, 1)
        
        return all_samples
    
    def save_checkpoint(self, epoch, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'diffusion_state_dict': self.diffusion.state_dict(),
            'condition_encoder_state_dict': self.condition_encoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.ema is not None:
            checkpoint['ema_shadow'] = self.ema.shadow
        
        # 保存常规检查点
        save_path = os.path.join(self.config.CHECKPOINTS_DIR, f'checkpoint_epoch_{epoch}.pt')
        torch.save(checkpoint, save_path)
        print(f"检查点已保存: {save_path}")
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.config.CHECKPOINTS_DIR, 'best_model.pt')
            torch.save(checkpoint, best_path)
            print(f"最佳模型已保存: {best_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.diffusion.load_state_dict(checkpoint['diffusion_state_dict'])
        self.condition_encoder.load_state_dict(checkpoint['condition_encoder_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.ema is not None and 'ema_shadow' in checkpoint:
            self.ema.shadow = checkpoint['ema_shadow']
        
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f"检查点已加载: {checkpoint_path}")
        print(f"从 epoch {self.current_epoch}, step {self.global_step} 继续训练")
    
    def train(self):
        """完整训练流程"""
        print("="*60)
        print("开始训练")
        print("="*60)
        
        best_loss = float('inf')
        
        for epoch in range(self.current_epoch, self.config.NUM_EPOCHS):
            # 训练一个epoch
            avg_loss = self.train_epoch(epoch)
            
            print(f"\nEpoch {epoch+1}/{self.config.NUM_EPOCHS} - 平均损失: {avg_loss:.4f}")
            
            # 更新学习率
            if self.scheduler is not None:
                self.scheduler.step()
            
            # 生成样本
            if self.config.VISUALIZE_SAMPLES and (epoch + 1) % 5 == 0:
                print("生成样本图像...")
                samples = self.sample_images(self.config.NUM_VIS_SAMPLES)
                
                # 保存样本
                from torchvision.utils import make_grid, save_image
                grid = make_grid(samples, nrow=4, padding=2, normalize=False)
                save_image(grid, os.path.join(self.config.LOGS_DIR, f'samples_epoch_{epoch+1}.png'))
                
                # TensorBoard
                self.writer.add_image('Generated_Samples', grid, epoch)
            
            # 保存检查点
            if (epoch + 1) % self.config.SAVE_INTERVAL == 0:
                is_best = avg_loss < best_loss
                if is_best:
                    best_loss = avg_loss
                self.save_checkpoint(epoch + 1, is_best)
        
        print("\n训练完成!")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='训练条件扩散模型')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(Config.SEED)
    np.random.seed(Config.SEED)
    
    # 创建训练器
    trainer = Trainer(Config)
    
    # 加载检查点（如果指定）
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # 开始训练
    trainer.train()


if __name__ == "__main__":
    main()


