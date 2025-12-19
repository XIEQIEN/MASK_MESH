、

FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    vim \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 设置Python别名
RUN ln -sf /usr/bin/python3.10 /usr/bin/python

# 升级pip
RUN python -m pip install --upgrade pip

# 安装PyTorch (CUDA 11.8)
RUN pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu118

# 安装其他Python依赖
RUN pip install \
    nibabel==5.2.0 \
    numpy==1.24.3 \
    scipy==1.11.3 \
    pandas==2.0.3 \
    scikit-learn==1.3.2 \
    matplotlib==3.8.0 \
    seaborn==0.13.0 \
    pyyaml==6.0.1 \
    tensorboard==2.14.0 \
    tqdm==4.66.1 \
    trimesh==3.23.0 \
    statsmodels==0.14.0 \
    einops==0.7.0

# 创建工作目录
WORKDIR /workspace

# 复制代码
COPY . /workspace/

# 创建数据目录
RUN mkdir -p /data /outputs

# 设置权限
RUN chmod +x /workspace/*.sh 2>/dev/null || true

# 默认命令
CMD ["bash"]
