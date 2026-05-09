FROM python:3.10-slim

WORKDIR /app

# 设置环境变量
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV TRANSFORMERS_CACHE=/app/models
ENV WHISPER_CACHE_DIR=/app/models

# 安装系统依赖（FFmpeg、Git 等）
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    gcc \
    g++ \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 下载 Whisper base 模型（中文支持）
RUN python -c "import whisper; whisper.load_model('base')"

# 下载 CLIP 模型
RUN python -c "import clip; clip.load('ViT-L/14', device='cpu')"

# 复制应用代码
COPY . .

# 创建数据目录
RUN mkdir -p /app/data/transcripts /app/data/frames /app/data/indexes /app/models

# 暴露端口
EXPOSE 8501

# 启动命令
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
