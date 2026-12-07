# syandaV8 D20 — 验证码识别服务（独立可运行）

26 种验证码类型的本地识别服务：文字点选、图标点选、滑块、旋转、九宫格、轨迹拖动、场景点选、算式识别等。
全部模型与字形库随仓库分发，**clone 下来即可运行，不需要联网下载权重**。

## 版本

| 项 | 值 |
|---|---|
| 版本 | **D20** |
| 题型 | 26 |
| Python | 3.12+（Dockerfile 用 3.12-slim；本机 3.14 验证通过） |
| 服务名 | `syandaV8` |

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run.py                     # 默认 0.0.0.0:15666
```

```bash
curl http://127.0.0.1:15666/health
# {"code":0,"message":"ok","data":{"service":"syandaV8","version":"D20","types":26,"status":"running"}}
```

`requirements.txt` 已带 `--extra-index-url https://download.pytorch.org/whl/cpu`，torch/torchvision 安装的是 CPU 轮子，无需 CUDA。

## 实测成绩（D20 账本，真实素材）

判定线：`n>=20` 且 `>=85%`。

| 型 | 名称 | n | 通过率 |
|---|---|---:|---:|
| 1001 | 英数混合OCR | 300 | 95.3% |
| 1002 | 纯数字OCR | 166 | 97.6% |
| 1003 | 纯字母OCR | 300 | 95.3% |
| 1004 | 极验三代滑动 | 212 | 100.0% |
| 1005 | 极验三代点选(选字) | 36 | 91.7% |
| 1006 | 极验三代点选(选物) | 95 | 87.4% |
| 1007 | 极验三代语序 | 22 | 95.5% |
| 1008 | 极验三代空间推理 | 100 | 94.0% |
| 1009 | 图形旋转滑块 | 36 | 88.9% |
| 1010 | 极验二代三代通用滑动 | 24 | 100.0% |
| 1011 | 长滑块专用 | 32 | 100.0% |
| 1012 | 极验四代滑动 | 212 | 100.0% |
| 1014 | 趣味消消乐 | 25 | 100.0% |
| 1015 | 极验四代选汉字 | 22 | 90.9% |
| 1016 | 极验四代点过 | 24 | 91.7% |
| 1017 | 极验四代点图标 | 95 | 87.4% |
| 1018 | 极验四代九宫格 | 24 | 95.8% |
| 1019 | 极验三代九宫格 | 23 | 91.3% |
| 1020 | 易盾滑动拼图 | 32 | 100.0% |
| 1021 | 易盾无感(点过) | — | 透传（无图挑战） |
| 1022 | 易盾点字 | 58 | 94.8% |
| 1023 | 易盾点图标 | 34 | 91.2% |
| 1024 | 趣味描边/沿轨 | 48 | 87.5% |
| 1025 | 轨迹拖动 | 36 | 97.2% |
| 1026 | 趣味图文组合点选 | 64 | 96.9% |
| 1027 | 算术验证码 | 40 | 100.0% |

25/26 型达标；1021 是行为风控，不出图、无点击目标，服务直接透传。

> 注：各行按各自评测集（厂商判定 / 人工真值 / 公开数据集）统计，不同来源的素材集不可直接横比。

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（同 `/`） |
| GET | `/ready` | 就绪检查（200/503，校验核心模型） |
| GET | `/types` | 26 型清单与各型参数 |
| GET | `/metrics` | 运行指标 |
| POST | `/solve` | 主识别接口 `{type,image,gap_image?,extra?}` |
| POST | `/solve/retry` | 带重试次数的识别 |
| POST | `/batch_solve` | 批量（≤50） |
| POST | `/apiv1/ocr` | 表单式文字识别 |
| POST | `/apiv1/slide` | 表单式滑块 |

`image` / `gap_image` 接受 base64、data-uri 或本地路径。

```bash
# 滑块
curl -X POST http://127.0.0.1:15666/solve -H "Content-Type: application/json" \
  -d '{"type":1004,"image":"<bg base64>","gap_image":"<gap base64>"}'

# 文字点选（words 为目标字，按顺序）
curl -X POST http://127.0.0.1:15666/solve -H "Content-Type: application/json" \
  -d '{"type":1005,"image":"<base64>","extra":{"words":["A","7","D"]}}'
```

`/types` 返回每一型的参数说明，集成时以它为准。

## 模型与目录

```
api/ solver/ cnn/ vendor/ __cache/ deploy/ reports/
run.py config.py VERSION requirements.txt Dockerfile docker-compose.yml
```

- `cnn/`：全部推理模型与路由 json（onnx / pt / npz / safetensors）
- `__cache/`：字形库 `glyphbank_multi.npz` + 1009 的 DINOv2 回退权重
- `cnn/rot1009_clip_visual_fp16.pt` 单文件 167 MB，超过 GitHub 100 MB 限制，仓库以 `part00`/`part01` 两段分发；**引擎首次用到 1009/1006 时自动拼接**到 `__cache/models/joined/`，拼接结果与单文件逐字节一致
- `.env` 为本地配置（端口等），不入库

## Docker

```bash
docker compose up -d --build
curl http://127.0.0.1:15666/health
```

离线构建、回滚、故障排查见 [deploy/DOCKER_DEPLOY.md](deploy/DOCKER_DEPLOY.md)。

## 文档

- [USAGE.md](USAGE.md) — 安装、题型参数、配置
- [DEPLOY.md](DEPLOY.md) — 服务器部署
- [deploy/DOCKER_DEPLOY.md](deploy/DOCKER_DEPLOY.md) — 容器化运维
- [deploy/offline_build.ps1](deploy/offline_build.ps1) — 离线镜像构建
- [deploy/smoke_remote.ps1](deploy/smoke_remote.ps1) — 部署后自检
- [reports/DELIVERY_D20_20261208.md](reports/DELIVERY_D20_20261208.md) — 交付清单与验证记录

## 许可证

见 [LICENSE](LICENSE)。
