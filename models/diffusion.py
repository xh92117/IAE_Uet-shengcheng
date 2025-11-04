"""
扩散模型核心 - DDPM/DDIM实现
Diffusion Model Core - DDPM/DDIM Implementation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm


class DiffusionModel(nn.Module):
    """
    条件扩散模型
    支持DDPM和DDIM采样
    """
    
    def __init__(self, unet, num_timesteps=1000, beta_start=0.0001, beta_end=0.02,
                 schedule_type='linear'):
        super().__init__()
        
        self.unet = unet
        self.num_timesteps = num_timesteps
        
        # 噪声调度
        if schedule_type == 'linear':
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif schedule_type == 'cosine':
            betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")
        
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        
        # 注册为buffer（不参与训练但会随模型保存）
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))
        
        # DDPM采样所需
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance_clipped', 
                           torch.log(posterior_variance.clamp(min=1e-20)))
    
    def _cosine_beta_schedule(self, timesteps, s=0.008):
        """余弦噪声调度"""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散过程：q(x_t | x_0)
        
        Args:
            x_start: [B, C, H, W] - 原始图像
            t: [B] - 时间步
            noise: [B, C, H, W] - 噪声（可选）
            
        Returns:
            x_t: [B, C, H, W] - 加噪后的图像
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_losses(self, x_start, t, condition=None, noise=None, loss_type='l2'):
        """
        计算训练损失
        
        Args:
            x_start: [B, C, H, W] - 原始图像
            t: [B] - 时间步
            condition: 条件信息
            noise: 噪声
            loss_type: 损失类型
            
        Returns:
            loss: 标量损失
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # 前向扩散
        x_noisy = self.q_sample(x_start, t, noise)
        
        # 预测噪声
        predicted_noise = self.unet(x_noisy, t, condition)
        
        # 计算损失
        if loss_type == 'l1':
            loss = F.l1_loss(predicted_noise, noise)
        elif loss_type == 'l2':
            loss = F.mse_loss(predicted_noise, noise)
        elif loss_type == 'huber':
            loss = F.smooth_l1_loss(predicted_noise, noise)
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        
        return loss
    
    @torch.no_grad()
    def p_sample(self, x, t, condition=None):
        """
        单步反向采样：p(x_{t-1} | x_t)
        
        Args:
            x: [B, C, H, W] - 当前噪声图像
            t: [B] - 时间步
            condition: 条件信息
            
        Returns:
            x_{t-1}: [B, C, H, W] - 去噪后的图像
        """
        # 预测噪声
        predicted_noise = self.unet(x, t, condition)
        
        # 提取参数
        betas_t = self._extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x.shape)
        
        # 计算均值
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
        )
        
        if t[0] == 0:
            return model_mean
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise
    
    @torch.no_grad()
    def p_sample_loop(self, shape, condition=None, progress=True):
        """
        完整的DDPM采样循环
        
        Args:
            shape: 输出形状 [B, C, H, W]
            condition: 条件信息
            progress: 是否显示进度条
            
        Returns:
            samples: [B, C, H, W] - 生成的图像
        """
        device = next(self.parameters()).device
        b = shape[0]
        
        # 从纯噪声开始
        img = torch.randn(shape, device=device)
        
        timesteps = list(range(self.num_timesteps))[::-1]
        
        if progress:
            timesteps = tqdm(timesteps, desc='Sampling')
        
        for t in timesteps:
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            img = self.p_sample(img, t_batch, condition)
        
        return img
    
    @torch.no_grad()
    def ddim_sample(self, shape, condition=None, steps=50, eta=0.0, progress=True):
        """
        DDIM采样（更快的采样方法）
        
        Args:
            shape: 输出形状 [B, C, H, W]
            condition: 条件信息
            steps: 采样步数（比DDPM少）
            eta: 随机性参数（0=确定性采样，1=DDPM采样）
            progress: 是否显示进度条
            
        Returns:
            samples: [B, C, H, W] - 生成的图像
        """
        device = next(self.parameters()).device
        b = shape[0]
        
        # 从纯噪声开始
        img = torch.randn(shape, device=device)
        
        # 选择时间步子集
        step_size = self.num_timesteps // steps
        timesteps = list(range(0, self.num_timesteps, step_size))[::-1]
        
        if progress:
            timesteps = tqdm(timesteps, desc='DDIM Sampling')
        
        for i, t in enumerate(timesteps):
            t_batch = torch.full((b,), t, device=device, dtype=torch.long)
            
            # 预测噪声
            predicted_noise = self.unet(img, t_batch, condition)
            
            # 提取alpha
            alpha_t = self._extract(self.alphas_cumprod, t_batch, img.shape)
            
            # 计算x_0的预测
            alpha_t_sqrt = torch.sqrt(alpha_t)
            one_minus_alpha_t_sqrt = torch.sqrt(1 - alpha_t)
            pred_x0 = (img - one_minus_alpha_t_sqrt * predicted_noise) / alpha_t_sqrt
            
            # Clip预测的x_0
            pred_x0 = torch.clamp(pred_x0, -1, 1)
            
            if i < len(timesteps) - 1:
                # 下一个时间步
                t_next = timesteps[i + 1]
                alpha_t_next = self.alphas_cumprod[t_next]
                
                # 计算方差
                sigma_t = eta * torch.sqrt(
                    (1 - alpha_t_next) / (1 - alpha_t) * (1 - alpha_t / alpha_t_next)
                )
                
                # 预测x_{t-1}
                c1 = torch.sqrt(alpha_t_next)
                c2 = torch.sqrt(1 - alpha_t_next - sigma_t ** 2)
                noise = torch.randn_like(img) if eta > 0 else 0
                
                img = c1 * pred_x0 + c2 * predicted_noise + sigma_t * noise
            else:
                img = pred_x0
        
        return img
    
    def _extract(self, a, t, x_shape):
        """
        从a中提取t对应的值，并reshape为[B, 1, 1, 1]以便广播
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))
    
    def forward(self, x, condition=None):
        """
        训练时的前向传播
        
        Args:
            x: [B, C, H, W] - 输入图像
            condition: 条件信息
            
        Returns:
            loss: 训练损失
        """
        device = x.device
        b = x.shape[0]
        
        # 随机采样时间步
        t = torch.randint(0, self.num_timesteps, (b,), device=device).long()
        
        # 计算损失
        loss = self.p_losses(x, t, condition)
        
        return loss

