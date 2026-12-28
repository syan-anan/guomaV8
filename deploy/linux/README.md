# syandaV8 D21 — Linux Docker 部署

thin 与 full 使用同一项目代码和模型。thin 将 Python 依赖放在宿主机挂载目录，full 将依赖打入镜像；模型仍从项目目录挂载。D21 已在湖北 160.202.254.65 构建 thin 镜像并上线运行（容器 syandaV8，:15666）。

| 方案 | 依赖位置 | 启动条件 |
|---|---|---|
| thin | deploy/linux/venv -> /opt/venv | 首次需联网安装依赖 |
| full | 镜像内 | 在联网构建机打包后可搬运 |

历史 D20 thin 镜像实测 182 MB；本次增加中文字体和校验文件，D20.1 镜像大小待构建后实测。模型资源清单共 254 项、约 2.75 GiB，另需依赖、模型拼接缓存和日志空间。

## 构建、启动和停止

在完整项目的 deploy/linux 目录运行：

~~~bash
./build.sh thin
./up.sh thin
./smoke.sh
# full 使用 ./build.sh full 和 ./up.sh full
# 停止 thin
docker compose down
# 停止 full
docker compose -f docker-compose.full.yml down
~~~

up.sh 等待 /ready，而不只等待进程启动。smoke.sh 使用 Python 解析 JSON，检查 /health、/ready 和 26 个唯一题型编号。接口清单通过不代表 26 型真实识别准确率。

## 依赖恢复

thin 的 entrypoint.sh 校验 requirements-linux.txt 的哈希、Python ABI 和已安装固定版本。只有完整安装并校验成功才写 .dependencies-ready。中断安装、升级依赖或版本漂移后，下次启动自动重试。

安装失败时看 docker compose logs。若服务器不联网，使用已构建的 full 镜像；不要直接跨系统复制 Windows 虚拟环境。

## 挂载和资源限制

| 宿主路径 | 容器路径 | 模式 |
|---|---|---|
| ../../cnn | /app/cnn | 只读 |
| ../../solver（仅 thin） | /app/solver | 只读 |
| ../../vendor（仅 thin） | /app/vendor | 只读 |
| ../../__cache | /app/__cache | 读写 |
| ../../logs | /app/logs | 读写 |
| ./venv（仅 thin） | /opt/venv | 读写 |

默认端口 15666:15666，2 CPU、4 GiB 内存上限。CPU_THREADS=2、INFER_WORKERS=2、INFER_QUEUE_LIMIT=2，默认只预热 OCR。VLM 使用独立单工作线程池。低资源部署可将前三项设为 1，PRELOAD_MODE=none；大模型加载仍需足够内存。

镜像包含中文字体 fonts-wqy-microhei。models.manifest.json 和 tools 随镜像打包；更新代码时应重新构建对应镜像，避免 api 与挂载的 solver 版本不同。

## 完整性与准确率

~~~bash
docker compose exec -T solver /opt/venv/bin/python /app/tools/check_models.py --deep
# full 改用以下命令
docker compose -f docker-compose.full.yml exec -T solver python /app/tools/check_models.py --deep
~~~

/ready 只做资源大小与元数据检查，--deep 校验全量 SHA-256。分片 CLIP 在首次使用时校验并原子拼接到 __cache/models/joined；原始分片保持不变。

使用 extra.target 的语义选择需要额外配置可访问的 VLM_URL、VLM_MODEL、VLM_KEY。/ready 中 VLM 状态为 not_checked；VLM 故障返回 -502、超时返回 -504。extra.positions 是调用方已经提供的答案，不是图像识别成绩。

## 离线搬运 full

~~~bash
# 构建机
docker save syandav8:d21-linux-full | gzip > syandav8_d21_linux.tar.gz
# 服务器
gunzip -c syandav8_d20_1_linux.tar.gz | docker load
~~~

还需搬运项目模型、字形库和 Compose 挂载目录。离线服务器使用 docker compose -f docker-compose.full.yml up -d 启动已加载的镜像，避免再次请求构建。固定小样本与评测说明见项目 tests/fixtures/README.md。
