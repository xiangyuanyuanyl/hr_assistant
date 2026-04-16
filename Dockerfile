FROM python:3.11-slim

WORKDIR /app

# 安装系统依赖 (构建 C++ 扩展所需)
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# 使用清华源加速安装
RUN pip install --no-cache-dir -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

COPY . .

# 创建数据目录
RUN mkdir -p knowledge_base vector_db

EXPOSE 8000

CMD ["python", "app.py"]