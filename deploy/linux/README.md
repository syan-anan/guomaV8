# syandaV8 D20 — Linux Docker 部署

两套方案，功能与通过率完全一致（同一份代码、同一批模型、同一套依赖），区别只在“依赖放在哪里”。

| 方案 | 镜像大小 | 依赖位置 | 适用 |
|---|---:|---|---|
| **thin（默认）** | **182 MB** | 宿主机目录 `deploy/linux/venv`（`/opt/venv`） | 有外网、要小镜像 |
| **full** | ~1.1 GB | 打进镜像 | 离线服务器、不想首次装依赖 |

模型（1.37 GB）两套都不进镜像，始终从宿主机 `cnn/` 与 `__cache/` 挂载。

## 先说清楚 200 MB 这件事

- **镜像可以 ≤200 MB**：thin 方案用多阶段构建：`debian:bookworm-slim` 82 MB + 官方 python 的 `/usr/local` 38 MB + 系统库与代码 ≈ **182 MB**（`docker images` 实测）。
- **服务器总占用不可能 ≤200 MB**：仅 `cnn/` 就是 **1371 MB**，`__cache/` 87 MB；再加 Python 依赖（torch 安装后约 500 MB、opencv 约 90 MB、scipy 约 110 MB）≈ **2.4 GB**。
- 所以 thin 方案用 **bind mount**（不是 docker volume）把依赖和模型放在宿主机：`docker system df` 里只有 150 MB 镜像；宿主机磁盘上仍是约 2.4 GB。
- 谁要“镜像里全都有、还不超 200 MB”，在 Python + torch 技术栈下物理上做不到；只能是本方案或 C++ 重写。

## 目录要求

把本目录（`deploy/linux`）放进项目根，和 `cnn/`、`__cache/` 同级：

```
<project>/
  api/  solver/  vendor/  cnn/  __cache/
  run.py  config.py  VERSION
  deploy/linux/{Dockerfile, docker-compose.yml, ...}
```

## thin 方案（镜像 ~150 MB）

```bash
cd deploy/linux
./build.sh thin          # 构建，约 1 分钟
./up.sh thin             # 启动；首次会装依赖，5–10 分钟
./smoke.sh               # /health + /ready + 26 型清单
```

首次启动时 `entrypoint.sh` 检测到 `/opt/venv` 为空，会创建 venv 并 `pip install`：

- 依赖落到宿主机的 `deploy/linux/venv/`
- 之后重启秒起
- 需要外网（torch 走 `download.pytorch.org` CPU 源，约 200 MB）

## full 方案（镜像 ~1.1 GB，离线可用）

```bash
cd deploy/linux
./build.sh full          # 需要外网拉依赖，构建 5–10 分钟
./up.sh full
./smoke.sh
```

依赖全在镜像里，宿主机只需 `cnn/` 与 `__cache/`。

## 挂载与端口

| 宿主路径 | 容器路径 | 模式 |
|---|---|---|
| `../../cnn` | `/app/cnn` | 只读 |
| `../../__cache` | `/app/__cache` | 读写（1009 分片拼接落盘） |
| `../../solver` | `/app/solver` | 只读 |
| `../../vendor` | `/app/vendor` | 只读 |
| `../../logs` | `/app/logs` | 读写 |
| `./venv`（仅 thin） | `/opt/venv` | 读写 |

- 端口：`15666:15666`，环境变量 `HOST/PORT/INFER_TIMEOUT/OCR_KEEPCASE`
- 改端口：编辑 compose 的 `ports` 与 `PORT`

## 通过率不降的依据

- 代码、模型、依赖版本与本机 D20 完全相同
- 唯一差异是 torch 用 CPU 轮子、opencv 用 headless 版（API 相同，纯推理无 GUI 依赖）
- 1009/1006 首次用到 CLIP 时会把 `part00/part01` 拼成权重，哈希与单文件一致（`14ECBCFD…74AA6`）
- 验收：`./smoke.sh` 返回 `types=26/26` 且 `/ready` 为 true

## 已知限制

- thin 首次启动慢（装依赖），且依赖目录绑定在宿主机，迁移时整个 `deploy/linux/venv` 一起搬
- 镜像基于 `python:3.12-slim`；`libgl1` 不需要（headless OpenCV）
- 容器以 root 运行（bootstrap 要写 `/opt/venv`）；如需非 root，先手动创建 venv 再改 compose `user:`

## 依赖实测（Linux x86_64 / cp312）

| 项 | 数值 |
|---|---:|
| 运行时 wheel 总量 | 约 455 MB（压缩包） |
| 安装后 site-packages | 约 1.0 GB |
| 其中 torch CPU 轮子 | 199.8 MB（安装后约 500 MB） |
| opencv headless 轮子 | 58.4 MB |
| scipy / onnxruntime / numpy | 33.7 / 22.1 / 15.9 MB |
| ddddocr（含 3 个内置 onnx） | 72.5 MB |

> 在 Windows 上 `pip` 会按 `sys_platform=="win32"` 额外拉一次完整 `opencv-python`（75.6 MB）；
> Linux 容器里 ddddocr 只声明 `opencv-python-headless`，不会装完整版。

## 离线搬运（full）

```bash
# 构建机上
docker save syandav8:d20-linux-full | gzip > syandav8_d20_linux.tar.gz
# 服务器上
gunzip -c syandav8_d20_linux.tar.gz | docker load
```
