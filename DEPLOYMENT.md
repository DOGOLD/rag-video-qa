# RAG 视频问答系统 - Docker 部署指南

## 快速开始

### 前提条件
- 安装 Docker 和 Docker Compose
- 至少 10GB 可用磁盘空间（用于存储模型和视频数据）

### 部署步骤

1. **克隆或下载项目**：
   ```bash
   # 如果是 git 仓库
   git clone <仓库地址>
   cd RAG问答系统
   ```

2. **构建 Docker 镜像**（首次运行需要下载模型，可能需要较长时间）：
   ```bash
   docker-compose build
   ```

3. **启动容器**：
   ```bash
   docker-compose up -d
   ```

4. **访问应用**：
   - 打开浏览器访问：http://localhost:8501
   - 如果需要远程访问，使用服务器 IP：http://<服务器IP>:8501

### 停止服务

```bash
docker-compose down
```

## 目录结构

```
RAG问答系统/
├── data/           # 视频数据和索引（自动创建）
│   ├── transcripts/ # 音频转录结果
│   ├── frames/      # 帧嵌入数据
│   └── indexes/     # 向量索引
├── models/         # 预下载的模型（自动创建）
├── main.py         # 主应用入口
├── Dockerfile      # Docker 配置
├── docker-compose.yml # Docker Compose 配置
└── requirements.txt   # Python 依赖
```

## 配置说明

### 修改端口

如果需要修改服务端口，可以编辑 `docker-compose.yml`：

```yaml
ports:
  - "8501:8501"  # 左边是宿主机端口，右边是容器端口
```

### 数据持久化

- `data/` 目录：存储视频处理后的转录、帧嵌入和向量索引，容器删除后数据仍保留
- `models/` 目录：存储预下载的 AI 模型，避免重复下载

## 注意事项

1. **首次构建**：首次构建镜像时会下载 Whisper 和 CLIP 模型，需要耐心等待
2. **GPU 支持**：如果需要使用 GPU 加速，需要安装 NVIDIA Docker 并修改 Dockerfile
3. **网络访问**：确保服务器防火墙允许 8501 端口的入站连接
4. **OpenAI API Key**：使用前需要在应用界面中配置您的 OpenAI API Key

## 常见问题

### Q: 构建失败，提示找不到某些依赖？
A: 确保 Docker 版本足够新，并且网络可以访问 PyPI 和 Hugging Face

### Q: 启动后无法访问？
A: 检查端口是否被占用，或者防火墙是否阻止了 8501 端口

### Q: 视频处理很慢？
A: 建议使用 GPU 加速，或升级服务器配置
