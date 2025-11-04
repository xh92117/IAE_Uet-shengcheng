"""
UNet架构 - 用于扩散模型的去噪网络
UNet Architecture for Diffusion Model Denoising
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码（用于时间步编码）"""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class AttentionBlock(nn.Module):
    """自注意力模块"""
    
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        
    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        
        # Reshape for multi-head attention
        q = q.view(B, self.num_heads, C // self.num_heads, H * W).transpose(2, 3)
        k = k.view(B, self.num_heads, C // self.num_heads, H * W).transpose(2, 3)
        v = v.view(B, self.num_heads, C // self.num_heads, H * W).transpose(2, 3)
        
        # Attention
        scale = (C // self.num_heads) ** -0.5
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        h = torch.matmul(attn, v)
        
        # Reshape back
        h = h.transpose(2, 3).contiguous().view(B, C, H, W)
        h = self.proj(h)
        
        return x + h


class ResidualBlock(nn.Module):
    """残差块（带时间和条件嵌入）"""
    
    def __init__(self, in_channels, out_channels, time_emb_dim, 
                 condition_dim=None, dropout=0.1):
        super().__init__()
        
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.condition_mlp = None
        if condition_dim is not None:
            self.condition_mlp = nn.Sequential(
                nn.SiLU(),
                nn.Linear(condition_dim, out_channels)
            )
        
        self.block1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1)
        )
        
        self.block2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1)
        )
        
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x, time_emb, condition_emb=None):
        h = self.block1(x)
        
        # 添加时间嵌入
        time_emb = self.time_mlp(time_emb)
        h = h + time_emb[:, :, None, None]
        
        # 添加条件嵌入
        if condition_emb is not None and self.condition_mlp is not None:
            condition_emb = self.condition_mlp(condition_emb)
            h = h + condition_emb[:, :, None, None]
        
        h = self.block2(h)
        
        return h + self.shortcut(x)


class Downsample(nn.Module):
    """下采样层"""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
    
    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """上采样层"""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1)
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    条件UNet用于扩散模型
    带有时间步嵌入、条件嵌入和注意力机制
    """
    
    def __init__(self, image_channels=3, base_channels=64, 
                 channel_multipliers=[1, 2, 4, 8],
                 attention_resolutions=[8, 16, 32],
                 num_res_blocks=2,
                 time_emb_dim=256,
                 condition_dim=None,
                 num_classes=None,
                 dropout=0.1):
        super().__init__()
        
        self.image_channels = image_channels
        self.base_channels = base_channels
        self.time_emb_dim = time_emb_dim
        self.condition_dim = condition_dim
        
        # 时间步嵌入
        self.time_embeddings = SinusoidalPositionEmbeddings(time_emb_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim)
        )
        
        # 类别嵌入（如果使用）
        if num_classes is not None:
            self.class_emb = nn.Embedding(num_classes, condition_dim)
        else:
            self.class_emb = None
        
        # 初始卷积
        self.init_conv = nn.Conv2d(image_channels, base_channels, 3, padding=1)
        
        # 编码器（下采样路径）
        self.encoder_blocks = nn.ModuleList()
        self.encoder_attns = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        
        channels = [base_channels]
        now_channels = base_channels
        
        for i, mult in enumerate(channel_multipliers):
            out_channels = base_channels * mult
            
            for _ in range(num_res_blocks):
                self.encoder_blocks.append(
                    ResidualBlock(now_channels, out_channels, time_emb_dim, 
                                condition_dim, dropout)
                )
                now_channels = out_channels
                channels.append(now_channels)
                
                # 添加注意力
                if i in attention_resolutions:
                    self.encoder_attns.append(AttentionBlock(now_channels))
                else:
                    self.encoder_attns.append(nn.Identity())
            
            # 下采样（最后一层不下采样）
            if i != len(channel_multipliers) - 1:
                self.downsample_blocks.append(Downsample(now_channels))
                channels.append(now_channels)
            else:
                self.downsample_blocks.append(nn.Identity())
        
        # 中间层
        self.middle_block1 = ResidualBlock(now_channels, now_channels, 
                                          time_emb_dim, condition_dim, dropout)
        self.middle_attn = AttentionBlock(now_channels)
        self.middle_block2 = ResidualBlock(now_channels, now_channels, 
                                          time_emb_dim, condition_dim, dropout)
        
        # 解码器（上采样路径）
        self.decoder_blocks = nn.ModuleList()
        self.decoder_attns = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()
        
        for i, mult in reversed(list(enumerate(channel_multipliers))):
            out_channels = base_channels * mult
            
            for j in range(num_res_blocks + 1):
                self.decoder_blocks.append(
                    ResidualBlock(now_channels + channels.pop(), out_channels,
                                time_emb_dim, condition_dim, dropout)
                )
                now_channels = out_channels
                
                # 添加注意力
                if i in attention_resolutions:
                    self.decoder_attns.append(AttentionBlock(now_channels))
                else:
                    self.decoder_attns.append(nn.Identity())
            
            # 上采样（最后一层不上采样）
            if i != 0:
                self.upsample_blocks.append(Upsample(now_channels))
            else:
                self.upsample_blocks.append(nn.Identity())
        
        # 最终输出层
        self.final_block = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, image_channels, 3, padding=1)
        )
    
    def forward(self, x, time, condition=None, class_labels=None):
        """
        Args:
            x: [B, C, H, W] - 输入图像
            time: [B] - 时间步
            condition: [B, condition_dim] - 条件向量（可选）
            class_labels: [B] - 类别标签（可选）
        """
        # 时间嵌入
        time_emb = self.time_embeddings(time)
        time_emb = self.time_mlp(time_emb)
        
        # 条件嵌入
        condition_emb = None
        if condition is not None:
            condition_emb = condition
        elif class_labels is not None and self.class_emb is not None:
            condition_emb = self.class_emb(class_labels)
        
        # 初始卷积
        x = self.init_conv(x)
        
        # 编码器
        skip_connections = [x]
        for i, (res_block, attn, downsample) in enumerate(
            zip(self.encoder_blocks, self.encoder_attns, self.downsample_blocks)
        ):
            x = res_block(x, time_emb, condition_emb)
            x = attn(x)
            skip_connections.append(x)
            x = downsample(x)
        
        # 中间层
        x = self.middle_block1(x, time_emb, condition_emb)
        x = self.middle_attn(x)
        x = self.middle_block2(x, time_emb, condition_emb)
        
        # 解码器
        upsample_idx = 0
        for i, (res_block, attn) in enumerate(
            zip(self.decoder_blocks, self.decoder_attns)
        ):
            x = torch.cat([x, skip_connections.pop()], dim=1)
            x = res_block(x, time_emb, condition_emb)
            x = attn(x)
            
            # 每num_res_blocks+1个block后上采样
            if (i + 1) % (2 + 1) == 0 and upsample_idx < len(self.upsample_blocks):
                x = self.upsample_blocks[upsample_idx](x)
                upsample_idx += 1
        
        # 最终输出
        x = self.final_block(x)
        
        return x

