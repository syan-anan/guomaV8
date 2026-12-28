# 验证码识别服务 Dockerfile (D20 / standalone)
#
# 基础镜像必须 >= 3.12：
#   onnxruntime==1.29.0 / scipy==1.18.1 / pillow==12.3.0 只发布 manylinux_2_28 轮子，
#   python:3.10-slim 装不上（实测 cp310 最高 onnxruntime 1.16.3 / scipy 1.15.3）。
FROM python:3.12-slim

WORKDIR /app

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=15666

# 系统依赖：OpenCV / onnxruntime 运行库（bookworm 镜像源）
RUN set -eux; \
    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources; \
    else \
        sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list; \
    fi; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 libgl1 \
        ca-certificates fonts-wqy-microhei; \
    rm -rf /var/lib/apt/lists/*

# pip 需要认识 manylinux_2_28 标签
RUN python -m pip install -U pip setuptools wheel

# 1) torch 走官方 CPU 轮子（无 CUDA，镜像小一半）
RUN python -m pip install --default-timeout=300 \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchvision==0.29.2

# 2) 其余依赖（清华源）
COPY requirements.txt .
RUN python -m pip install --default-timeout=300 \
        -i https://pypi.tuna.tsinghua.edu.cn/simple \
        --trusted-host pypi.tuna.tsinghua.edu.cn \
        -r requirements.txt

# 3) 代码 + 模型（.dockerignore 已排除 __cache / dist / reports 等）
COPY . .

EXPOSE 15666

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:15666/ready',timeout=5).status==200 else 1)" || exit 1

CMD ["python", "run.py"]
