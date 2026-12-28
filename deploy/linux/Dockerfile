# syandaV8 D20 - Linux runtime (multi-stage, image ~182MB)
# 官方 python 镜像基础层 188MB，压不到 200MB 内；只拷它的 /usr/local 跑到 debian-slim 上。
# solver/vendor/cnn/__cache 全部挂载，镜像只保留系统 + /usr/local + api。
FROM python:3.12-slim-bookworm AS py

FROM debian:bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 ca-certificates fonts-wqy-microhei \
 && rm -rf /var/lib/apt/lists/* /usr/share/doc /usr/share/man /usr/share/locale

COPY --from=py /usr/local /usr/local
RUN rm -rf /usr/local/include /usr/local/lib/python3.12/idlelib \
           /usr/local/lib/python3.12/tkinter /usr/local/lib/python3.12/lib2to3 \
           /usr/local/lib/python3.12/pydoc_data /usr/local/lib/python3.12/test

WORKDIR /app

COPY deploy/linux/requirements-linux.txt /app/requirements-linux.txt
COPY run.py config.py VERSION models.manifest.json /app/
COPY api /app/api
COPY tools /app/tools
COPY deploy/linux/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

EXPOSE 15666
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:15666/ready',timeout=3).status==200 else 1)"

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
