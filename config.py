"""
配置文件 - 隧道缺陷图像生成项目
Configuration for Tunnel Defect Image Generation
"""
import os

class Config:
    # ==================== 路径配置 ====================
    # 数据路径
    IMAGES_DIR = "data/images"  # 更新为实际路径
    LABELS_DIR = "data/labels"  # 更新为实际路径
    CLASSES_FILE = os.path.join(LABELS_DIR, "classes.txt")
    OUTPUT_DIR = "generated"
    
    # 模型保存路径
    CHECKPOINTS_DIR = "checkpoints"
    LOGS_DIR = "logs"
    
    # ==================== 数据配置 ====================
    # 图像尺寸
    IMAGE_SIZE = 512  # 统一调整到512x512
    IMAGE_CHANNELS = 3  # RGB
    
    # YOLO标注格式
    YOLO_FORMAT = True
    
    # ==================== 模型配置 ====================
    # 扩散模型参数
    TIMESTEPS = 1000  # 扩散步数
    BETA_START = 0.0001  # 噪声调度起始值
    BETA_END = 0.02  # 噪声调度结束值
    
    # UNet架构参数
    UNET_CHANNELS = [64, 128, 256, 512]  # 各层通道数
    ATTENTION_RESOLUTIONS = [8, 16, 32]  # 使用注意力机制的分辨率
    DROPOUT = 0.1
    
    # 条件编码
    NUM_CLASSES = 6  # 缺陷类别数量
    CONDITION_DIM = 256  # 条件向量维度
    USE_LAYOUT_CONDITION = True  # 使用布局条件
    
    # ==================== 训练配置 ====================
    BATCH_SIZE = 4
    NUM_EPOCHS = 300
    LEARNING_RATE = 2e-4
    ADAM_BETAS = (0.9, 0.999)
    WEIGHT_DECAY = 0.0
    
    # 学习率调度
    LR_SCHEDULER = "cosine"  # cosine or linear
    WARMUP_EPOCHS = 10
    
    # EMA (Exponential Moving Average)
    USE_EMA = True
    EMA_DECAY = 0.9999
    
    # ==================== 生成配置 ====================
    # 生成策略
    BALANCE_STRATEGY = "inverse_frequency"  # inverse_frequency or uniform
    MIN_SAMPLES_PER_CLASS = 100  # 每个类别最少样本数
    TARGET_BALANCE_RATIO = 0.8  # 目标平衡比例（相对于最多类别）
    
    # 采样参数
    SAMPLING_STEPS = 50  # DDIM采样步数（比训练时少）
    GUIDANCE_SCALE = 3.0  # 条件引导强度
    
    # ==================== 设备配置 ====================
    DEVICE = "cuda"  # cuda or cpu
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # ==================== 其他配置 ====================
    SEED = 42
    SAVE_INTERVAL = 10  # 每N个epoch保存一次
    LOG_INTERVAL = 50  # 每N个batch记录一次
    
    # 可视化
    VISUALIZE_SAMPLES = True
    NUM_VIS_SAMPLES = 8
    
    @classmethod
    def create_dirs(cls):
        """创建必要的目录"""
        dirs = [
            cls.OUTPUT_DIR,
            cls.CHECKPOINTS_DIR,
            cls.LOGS_DIR,
            os.path.join(cls.OUTPUT_DIR, "images"),
            os.path.join(cls.OUTPUT_DIR, "labels"),
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
    
    @classmethod
    def load_classes(cls):
        """加载类别名称"""
        with open(cls.CLASSES_FILE, 'r', encoding='utf-8') as f:
            classes = [line.strip() for line in f if line.strip()]
        return classes

