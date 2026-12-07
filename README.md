# syandaV8 D19 — 验证码识别服务（独立可运行）

26 种验证码类型的本地识别服务：文字点选、图标点选、滑块、旋转、九宫格、轨迹拖动、场景点选、算式识别等。
全部模型与字形库随仓库分发，**clone 下来即可运行，不需要联网下载权重**。

## 版本

| 项 | 值 |
|---|---|
| 版本 | D19 |
| 题型 | 26 |
| Python | 3.12+（Dockerfile 用 3.12-slim；本机 3.14 亦验证通过） |
| 服务名 | `syandaV8` |

## 快速开始

```bash
pip install -r requirements.txt
python run.py          # 默认 0.0.0.0:15666
```

```bash
curl http://127.0.0.1:15666/health
# {"code":0,"message":"ok","data":{"service":"syandaV8","version":"D19","types":26,"status":"running"}}
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查（同 `/`） |
| GET | `/ready` | 就绪检查（200/503） |
| GET | `/types` | 26 型清单与各型参数 |
| GET | `/metrics` | 运行指标 |
| POST | `/solve` | 主识别接口 `{type,image,gap_image?,extra?}` |
| POST | `/solve/retry` | 带重试次数的识别 |
| POST | `/batch_solve` | 批量（≤50） |
| POST | `/apiv1/ocr` | 表单式文字识别 |
| POST | `/apiv1/slide` | 表单式滑块 |

请求示例：

```bash
curl -X POST http://127.0.0.1:15666/solve \
  -H "Content-Type: application/json" \
  -d '{"type":1004,"image":"<base64 或 data-uri>"}'
```

`/types` 返回每一型的参数说明，集成时以它为准。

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

## 说明

- 字形库在 `__cache/glyphbank_*.npz`，已随仓库提交（`.gitignore` 中有显式例外），1015/1026 依赖它。
- 首次请求 1009 需要把分片拼成完整权重，会慢几秒，属正常。
- 许可证见 [LICENSE](LICENSE)。
