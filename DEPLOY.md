# syandaV8 D21 — 部署指南

Docker 配置使用 Python 3.12，本工作站使用 Python 3.14.6 完成验证。离线模型、配置和字形库由 models.manifest.json 管理，共 254 项、2,954,371,231 字节；另需 Python 依赖和运行缓存空间。建议为全部题型准备至少 4 GiB 内存；只跑 OCR 的用量不代表全部题型用量。

## 本地运行

进入项目根目录后执行：

~~~powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py
~~~

Linux 使用 .venv/bin/python，依赖清单使用 deploy/linux/requirements-linux.txt，并按 deploy/linux/Dockerfile.full 安装 rapidocr-onnxruntime。Linux 文字匹配需要中文字体；容器已加入 fonts-wqy-microhei。macOS 和 ARM64 未在本次验证范围内。

需要配置时复制 .env.example 为 .env。默认监听 0.0.0.0:15666。Windows start.bat 也可启动；修改配置后重启服务。

## 日常电脑的低资源配置

~~~dotenv
CPU_THREADS=1
INFER_WORKERS=1
INFER_QUEUE_LIMIT=1
PRELOAD_MODE=none
PROCESS_PRIORITY=below_normal
~~~

默认值是 2 个 CPU 工作线程、2 个排队名额、每模型 2 个计算线程和 core 预热（只预热 OCR）。VLM 始终使用独立的单工作线程池。上述设置限制并发和计算线程；本机服务没有硬内存上限。大模型首次使用仍会增加内存。Windows 默认使用低于普通的进程优先级。

INFER_TIMEOUT 默认 120000 毫秒，一次请求的排队、重试和批量各项共享预算。队列满返回 -503；超时返回 -504。运行中的原生推理无法被强杀，超时后继续占用名额，避免请求反复超时导致无界堆积。

## Linux Docker

~~~bash
cd deploy/linux
./build.sh thin
./up.sh thin
./smoke.sh
~~~

thin 把依赖装入 deploy/linux/venv 挂载目录，首次需要网络。依赖版本和 Python ABI 的标记只在安装、校验全部通过后写入；中断后下次启动自动重试。full 使用 ./build.sh full、./up.sh full，依赖放在镜像内。

Compose 默认限制 2 CPU 和 4 GiB 内存。根目录 Compose 是另一套单镜像部署，容器名为 captcha-solver；deploy/linux thin 的容器名为 syandaV8，full 为 syandav8，二者都默认占用 15666，选择一套运行。

D21 在 D20.1 基础上合入 ddddocr 训练所得 clean-line OCR 路由与模型（+128 个 onnx，离线清单 254 项）；本地 Docker 已构建 D21 thin 镜像并在湖北 160.202.254.65:15666 上线。镜像大小以实际构建为准。

## 验证

~~~bash
python tools/check_models.py
python tools/check_models.py --deep
python tools/smoke.py --base-url http://127.0.0.1:15666
python tools/smoke.py --base-url http://127.0.0.1:15666 --regression
~~~

/health 表示进程可响应；/ready 检查离线资源大小和元数据引用；--deep 进一步串行校验 SHA-256。/types 必须有 26 个唯一编号；这不等同于 26 型真实准确率。/metrics 的 ok_rate 是接口成功率。

固定合成 OCR 集共 8 张，升级前后输出一致 8/8，真实答案完全正确 6/8。--regression 默认检查基线一致；加 --strict-answers 会因两张原有漏字返回失败。真实素材格式和评测命令见 tests/fixtures/README.md；限制 200 例和 50 MiB，不要求保留大批训练素材。

## VLM 边界

使用 extra.target 的 1016/1018/1019/1026 等语义选择需配置 VLM_URL、VLM_MODEL、VLM_KEY。extra.positions 已经是调用方给出的格位答案，只转换坐标；1021 无图挑战透传，不计入准确率。

/ready 不主动联网验证 VLM。VLM 连接、认证、空返回或解析失败返回 -502，超时返回 -504，不伪装成“无目标”。客户端超时应稍大于服务端预算。

## 排错和升级

- /ready 为 503：查看 problems，确认 cnn、vendor、字形库、外置 .data 和 models.manifest.json 完整。
- 依赖导入失败：确认正在使用项目虚拟环境和固定 requirements，避免混用系统 Python。
- -429：降低请求频率。所有识别入口共享每 IP 限流；批量按条数、重试按申请次数计数。
- -503：等待现有任务完成；先查看 /metrics 的 inference 队列，再按服务器资源决定并发。
- 模型分片：自动校验顺序、大小及 SHA-256，临时文件拼接完成后原子替换缓存；不修改原分片。

本次升级说明、验证范围与回滚清单见 reports/UPDATE_D20_1_20261211.md。当前工作站未构建 Docker 镜像，也未更新线上服务。
