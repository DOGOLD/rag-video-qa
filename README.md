# 📺 RAG 长视频问答系统

一个基于 Retrieval-Augmented Generation (RAG) 的长视频问答系统，支持本地视频文件和 YouTube 视频输入，让你可以通过自然语言查询视频内容。

## ✨ 功能特性

- 🎥 **多源视频输入**：支持本地视频文件上传和 YouTube 链接下载
- 🔊 **智能音频转录**：使用 Whisper 模型自动转录视频中的语音内容
- 👁️ **帧提取与嵌入**：使用 CLIP 模型提取视频帧特征
- 📖 **智能场景分割**：自动将长视频分割为语义连贯的场景片段
- 🔍 **向量检索**：使用 ChromaDB 构建向量索引，快速检索相关场景
- 💬 **智能问答**：结合 OpenAI 模型，基于视频内容回答问题
- 🌐 **Web 界面**：基于 Streamlit 的友好用户界面
- 🐳 **Docker 支持**：一键容器化部署

## 🛠️ 技术栈

| 模块 | 技术 | 版本 |
|------|------|------|
| 前端框架 | Streamlit | >=1.32.0 |
| 音频转录 | Whisper | >=0.10.0 |
| 视频处理 | FFmpeg / ffmpeg-python | - |
| 图像嵌入 | CLIP | >=2.6.0 |
| 向量数据库 | ChromaDB | >=0.4.22 |
| 语言模型 | OpenAI API | - |
| 视频下载 | yt-dlp | >=2024.1.23 |
| 机器学习 | PyTorch / scikit-learn | - |

## 🚀 快速开始

### 方式一：Docker 部署（推荐）

```bash
# 克隆项目
git clone https://github.com/yourusername/rag-video-qa.git
cd rag-video-qa

# 构建镜像
docker-compose build

# 启动服务
docker-compose up -d

# 访问应用
# http://localhost:8501
```

### 方式二：本地运行

#### 环境要求

- Python 3.10+
- FFmpeg
- 至少 8GB 内存（推荐 16GB+）

#### 安装依赖

```bash
# 克隆项目
git clone https://github.com/yourusername/rag-video-qa.git
cd rag-video-qa

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 安装 FFmpeg
# Ubuntu/Debian: sudo apt-get install ffmpeg
# macOS: brew install ffmpeg
# Windows: 下载并添加到 PATH
```

#### 运行应用

```bash
streamlit run main.py
```

访问 http://localhost:8501 即可使用。

## 📖 使用说明

### 1. 配置 API Key

在左侧边栏输入你的 OpenAI API Key：
- API Key：你的 OpenAI API 密钥
- Base URL：API 服务地址（默认使用 OpenAI 官方地址）
- 模型选择：系统会自动获取可用的模型列表

### 2. 输入视频

**方式一：上传本地视频**
- 选择「本地视频文件」
- 点击上传按钮，选择 MP4/MOV/AVI/MKV 格式的视频文件
- 点击「开始处理」

**方式二：YouTube 链接**
- 选择「YouTube链接」
- 输入 YouTube 视频链接
- （可选）上传 YouTube Cookies 文件以绕过登录验证
- 点击「开始处理」

### 3. 等待处理

视频处理需要一定时间，取决于视频长度和计算机性能：
1. 下载/上传视频
2. 音频转录
3. 帧提取与嵌入
4. 场景分割
5. 向量索引构建

### 4. 开始问答

处理完成后，在问答区域输入你的问题，例如：
- "视频中提到了哪些主要概念？"
- "第 5 分钟讲了什么内容？"
- "如何解决视频中提到的问题？"

## 📁 目录结构

```
rag-video-qa/
├── main.py              # 主应用入口
├── requirements.txt     # Python 依赖列表
├── Dockerfile           # Docker 配置
├── docker-compose.yml   # Docker Compose 配置
├── DEPLOYMENT.md        # 部署指南
├── config.py            # 配置文件
├── audio_transcriber.py # 音频转录模块
├── video_downloader.py  # 视频下载模块
├── frame_processor.py   # 帧处理模块
├── scene_segmenter.py   # 场景分割模块
├── vector_index.py      # 向量索引模块
├── qa_engine.py         # 问答引擎模块
├── data/                # 数据目录（自动创建）
│   ├── videos/          # 视频文件
│   ├── transcripts/     # 转录结果
│   ├── frames/          # 帧嵌入数据
│   └── indexes/         # 向量索引
└── models/              # 模型缓存目录（自动创建）
```

## ⚙️ 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `OPENAI_API_KEY` | OpenAI API 密钥 | - |
| `OPENAI_BASE_URL` | OpenAI API 地址 | https://api.openai.com/v1 |
| `TRANSFORMERS_CACHE` | 模型缓存目录 | ./models |
| `WHISPER_CACHE_DIR` | Whisper 模型目录 | ./models |

### 配置文件

编辑 `config.py` 可以修改以下参数：

```python
# 模型配置
WHISPER_MODEL = "base"  # 可选: tiny, base, small, medium, large-v3

# 目录配置
VIDEO_DIR = "./data/videos"
TRANSCRIPT_DIR = "./data/transcripts"
FRAME_DIR = "./data/frames"
INDEX_DIR = "./data/indexes"

# 处理配置
FRAME_SAMPLING_RATE = 2  # 每秒采样帧数
SCENE_MIN_DURATION = 30  # 最小场景时长（秒）
```

## 🐳 Docker 部署详解

### 构建镜像

```bash
docker-compose build
```

首次构建会下载 Whisper 和 CLIP 模型，可能需要 5-10 分钟。

### 启动服务

```bash
# 前台运行（查看日志）
docker-compose up

# 后台运行
docker-compose up -d

# 停止服务
docker-compose down
```

### 数据持久化

- `data/` 目录：存储视频、转录、帧嵌入和向量索引
- `models/` 目录：存储预下载的 AI 模型

这些目录会被挂载到容器中，容器删除后数据不会丢失。

## 🔧 常见问题

### Q: YouTube 下载失败，提示需要登录？
A: 这是 YouTube 的反爬机制。解决方案：
1. 在浏览器中登录 YouTube 账号
2. 使用浏览器插件（如 Get Cookies.txt LOCALLY）导出 cookies
3. 在上传视频时同时上传 cookies 文件

### Q: 视频处理很慢？
A: 视频处理需要大量计算资源：
- 音频转录：建议使用 GPU（需要安装 CUDA）
- 帧嵌入：CLIP 模型较大，建议使用 GPU
- 考虑缩短视频长度或使用 smaller 模型

### Q: OpenAI API Key 如何获取？
A: 访问 https://platform.openai.com/api-keys 获取

### Q: 可以使用其他语言模型吗？
A: 可以，只要支持 OpenAI API 兼容接口即可。修改 Base URL 和 API Key 即可。

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request！

### 开发流程

1. Fork 项目
2. 创建功能分支：`git checkout -b feature/your-feature`
3. 提交更改：`git commit -m 'Add some feature'`
4. 推送到分支：`git push origin feature/your-feature`
5. 创建 Pull Request

### 代码规范

- 使用 Python 3.10+
- 遵循 PEP 8 编码规范
- 使用类型注解
- 添加适当的注释

## 📄 许可证

MIT License

## 🙏 致谢

- [OpenAI Whisper](https://github.com/openai/whisper) - 音频转录
- [OpenAI CLIP](https://github.com/openai/clip) - 图像嵌入
- [ChromaDB](https://www.trychroma.com/) - 向量数据库
- [Streamlit](https://streamlit.io/) - Web 框架
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) - 视频下载

---

⭐ 如果这个项目对你有帮助，请给个 Star！

