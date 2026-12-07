# syandaV8 验证码服务 · Docker 部署手册

适用版本：D18（镜像内 `VERSION` 文件为版本号唯一真源）
服务形态：单容器 FastAPI + uvicorn，模型随镜像分发，无外部依赖、无数据库、无外网调用。

---

## 1. 交付物

| 文件 | 用途 |
|---|---|
| `Dockerfile` | 镜像构建（python:3.12-slim 基础） |
| `docker-compose.yml` | 单机编排，端口 15666 |
| `requirements.txt` | 全部依赖，版本已钉死 |
| `deploy/offline_build.ps1` | 离线构建/导出/导入脚本 |
| `deploy/smoke_remote.ps1` | 部署后验收脚本 |

模型在 `cnn/`（约 1.16 GB），字形库在 `__cache/glyphbank_*.npz`，两者都在构建上下文内且未被 `.dockerignore` 排除，**镜像自带模型，不需要挂载任何数据卷**。唯一可选挂载是 `./logs`（日志）。

---

## 2. 前置条件

| 项 | 要求 | 说明 |
|---|---|---|
| Docker | 24.0+ | 需要 BuildKit |
| Docker Compose | v2（`docker compose`） | 不是旧版 `docker-compose` |
| 磁盘 | >= 8 GB 可用 | 镜像约 2.5-3.5 GB（其中 cnn/ 模型 1.16 GB），构建缓存另计 |
| 内存 | >= 6 GB | 单进程峰值约 2-3 GB（26 型模型懒加载） |
| CPU | 4 核以上建议 | 无 GPU 需求，torch 用的是 CPU 轮子 |

基础镜像必须是 `python:3.12-slim`。原因：`onnxruntime==1.29.0` / `scipy==1.18.1` 只发布 manylinux_2_28 轮子，3.10 装不上。

---

## 3. 构建

### 3.1 在线构建（构建机能上网）

```bash
cd /opt/syandaV8
docker compose build
# 或不用 compose：
docker build -t syandav8:d18 .
```

Dockerfile 里的 pip 源：torch 走 `download.pytorch.org/whl/cpu`，其余走清华源，apt 走阿里云。国内构建通常 15-40 分钟，取决于带宽。

### 3.2 离线构建（目标机无外网）

见 `deploy/offline_build.ps1`。流程：

1. 联网机 `docker build` 出镜像
2. `docker save syandav8:d18 | gzip > syandav8_d18.tar.gz`
3. 传到目标机
4. `docker load -i syandav8_d18.tar.gz`
5. `docker compose up -d`（compose 里写 `image: syandav8:d18`，本地已有镜像就不会重新 build）

---

## 4. 启动 / 停止 / 状态

```bash
docker compose up -d              # 启动（后台）
docker compose ps                 # 状态，STATUS 应为 healthy
docker compose logs -f --tail=200 # 跟日志
docker compose restart            # 重启
docker compose down               # 停止并删除容器（镜像保留）
```

不用 compose 的等价命令：

```bash
docker run -d --name captcha-solver \
  --restart unless-stopped \
  -p 15666:15666 \
  --memory=4g \
  -e HOST=0.0.0.0 -e PORT=15666 \
  -e INFER_TIMEOUT=120000 -e LOG_LEVEL=info \
  -v /opt/syandaV8/logs:/app/logs \
  syandav8:d18
```

`--memory=4g` 是本手册建议值：单请求峰值约 2-3 GB，卡 4 GB 可以避免和其它服务抢内存，触发 OOM 时容器会被重启而不是拖垮宿主。

### 4.1 健康检查

```bash
curl -s http://127.0.0.1:15666/health
```

期望返回：

```json
{"code":0,"message":"ok","data":{"service":"syandaV8","version":"D18","types":26,"status":"running"},"type":null}
```

字段判读：

| 字段 | 期望 | 不满足时 |
|---|---|---|
| `code` | `0` | 服务未起来或路由异常 |
| `data.types` | `26` | 引擎注册表加载不全，查日志 |
| `data.version` | 与 `VERSION` 文件一致（D18） | 镜像里 VERSION 没更新 |
| `data.status` | `running` | — |

> 注：历史版本里 `service` 字段拼写为 `syandmV8`（少一个 a）。D18 已统一为 `syandaV8`。若拿到的是旧镜像看到 `syandmV8`，属已知拼写问题，不影响功能；验收脚本对两种写法都放行。

更严格的一步：

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:15666/ready
```

`200` = 核心模型文件齐全；`503` = 有模型缺失/空文件，响应体 `problems` 会列出文件名。这个探针专门用来防「进程活着但模型没打进去」的假在线。

---

## 5. 接口清单（与 api/server.py 实际路由一致）

| 方法 | 路径 | 入参 | 说明 |
|---|---|---|---|
| GET | `/` | — | 与 `/health` 同结构，供旧探针兼容 |
| GET | `/health` | — | 健康检查 |
| GET | `/types` | — | 返回 `{"types":[{"code":1001,"name":"..."}, ...]}` |
| GET | `/metrics` | — | 运行时长、总请求数、按类型统计 |
| GET | `/ready` | — | 就绪探针，200/503 |
| POST | `/solve` | JSON `SolveRequest` | 单张识别（带结果缓存） |
| POST | `/solve/retry?attempts=3` | JSON `SolveRequest` | 多次推理取最高置信度 |
| POST | `/batch_solve` | `{"items":[SolveRequest,...]}` | 批量，单次上限 50 |
| POST | `/apiv1/ocr` | form: `image`, `type` | 老接口兼容，固定走 1001 |
| POST | `/apiv1/slide` | form: `bg`, `gap` | 老接口兼容，固定走 1004 |

### 5.1 SolveRequest

```json
{
  "type": 1015,
  "image": "<base64 或 data:image/png;base64,...>",
  "gap_image": null,
  "extra": { "words": ["字1","字2"], "icons": [], "positions": null }
}
```

- `image` / `gap_image`：**裸 base64 或 data URI 都接受**。
- `extra` 按题型不同而不同：

| 题型 | extra 关键字段 |
|---|---|
| 1005 / 1015 / 1022 | `words`（待点选的文字序列） |
| 1006 / 1017 / 1023 | `icons`（图标的 base64 列表，按图例顺序） |
| 1007 | `phrase` |
| 1008 | `question` |
| 1018 / 1019 | `positions`，可选 `target` + `vlm_url` |
| 1014 | `ques`（有值时才走问答分支） |
| 1016 | `count`（默认 3），可选 `target`/`vlm_url`/`grid` |
| 1025 | `kind`、`color`，辅助图放 `gap_image` |
| 1026 | `icons`、`words`、`positions`，可选 `target`/`prompt_img` |

### 5.2 SolveResponse

```json
{"code":0,"message":"ok","type":1015,"name":"...","data":{},"conf":0.93,"cost_ms":812.5}
```

### 5.3 错误码

| code | 含义 |
|---|---|
| 0 | 成功 |
| -1 | 不支持的类型 / 未知错误 |
| -100 | 类型不存在 |
| -101 | 参数缺失或不合法 |
| -429 | 触发限流（默认 120 次/分钟/IP） |
| -500 | 内部异常 |
| -504 | 推理超时（`INFER_TIMEOUT`） |

限流取 `X-Forwarded-For` 首个地址；反代后部署务必带上这个头，否则所有请求算在反代 IP 上。

---

## 6. 环境变量

| 变量 | 默认值 | 影响 |
|---|---|---|
| `HOST` | `0.0.0.0` | 监听地址，容器内必须 0.0.0.0 |
| `PORT` | `15666` | 监听端口，改这里要同步改 compose 端口映射 |
| `INFER_TIMEOUT` | `120000`（毫秒） | 单请求推理超时。1016/1018 这类逐格型会连调多次模型，30s 不够，别调小 |
| `RATE_LIMIT_PER_MINUTE` | `120` | 每 IP 每分钟请求上限 |
| `LOG_LEVEL` | `info` | uvicorn 日志级别 |
| `APP_VERSION` | 读 `VERSION` 文件 | 仅用于展示，不要手工覆盖成和镜像不一致的值 |

`config.py` 会尝试加载项目根目录的 `.env`（`python-dotenv` 缺失时静默跳过），容器部署建议只用 `environment:`，不要往镜像里塞 .env。

---

## 7. 卷与端口

| 项 | 值 | 说明 |
|---|---|---|
| 端口 | `15666:15666` | 宿主:容器 |
| 卷 | `./logs:/app/logs` | 可选，只放日志；不挂也能跑（容器内自建目录） |

**不要挂载 `./__cache:/app/__cache`**。镜像里的 `__cache` 带字形库和模型分片，一旦被宿主空目录覆盖，1015 会静默降级（不报错、只是准确率掉），这是最容易踩的坑。D17 之前 compose 里确实有这一行，已删除，升级时请确认你的 compose 里没有它。

---

## 8. 冷启动与 1009 分片

- 容器 `start-period` 给了 180 秒，首次启动要加载 26 型注册表，1-3 分钟属于正常。
- 1009 的模型以分片形式存放，**首次请求时才拼合成完整文件**（写在容器内 `__cache/models/joined/`）。所以升级后第一张 1009 会慢（几秒到十几秒），之后恢复正常。
- 拼合产物在容器内，容器重建会重来一次，不影响正确性。

---

## 9. 回滚

升级前保留旧镜像 tag：

```bash
docker tag syandav8:d17 syandav8:d17_backup   # 升级前
# 出问题时
docker compose down
# 把 compose 里 image: 改成 syandav8:d17_backup（或旧 tag）
docker compose up -d
```

没有数据卷需要迁移：模型、字形库、代码全在镜像里，回滚就是换 tag。日志卷与新版本兼容。

---

## 10. 故障排查

| 症状 | 可能原因 | 处理 |
|---|---|---|
| 容器起不来，日志 `ModuleNotFoundError: dotenv` | 用了旧 requirements 且代码没有兜底 | 确认 `config.py` 里是 try/except 导入；D18 已兜底 |
| `/health` 502/连接拒绝 | 进程崩了或端口没映射 | `docker compose logs --tail=200`；`docker compose ps` |
| `/health` 的 `types` 不是 26 | 引擎目录没打进镜像（.dockerignore 排除过头） | 进容器 `ls /app/solver/engines` 数文件；检查 .dockerignore |
| `/ready` 503 | 模型缺失/0 字节 | 看 `problems` 字段；重新构建，别用增量缓存 `--no-cache` |
| 1015 准确率明显掉、但不报错 | `__cache` 被宿主目录覆盖，字形库没了 | 删掉 compose 里的 `__cache` 挂载，重建容器 |
| 1016/1018 大量 -504 | `INFER_TIMEOUT` 被调小 | 恢复 120000 |
| 大量 -429 | 反代没传 `X-Forwarded-For`，全部请求算一个 IP | 反代加头，或调高 `RATE_LIMIT_PER_MINUTE` |
| 容器被 OOMKilled | 内存上限太低或宿主内存不足 | `--memory=4g`，宿主留 >=2 GB 余量 |
| 首次请求特别慢 | 1009 分片拼合 + 模型懒加载 | 正常，预热一次即可 |

---

## 11. 验收清单（部署完逐条打勾）

1. `docker compose ps` -> `healthy`
2. `curl /health` -> `code=0`、`types=26`、`version` 与 VERSION 一致
3. `curl /ready` -> HTTP 200
4. `curl /types` -> 26 条
5. `deploy/smoke_remote.ps1 -BaseUrl http://127.0.0.1:15666` -> PASS
6. 任取一张真实验证码走 `/solve`，`code=0` 且 `data` 非空
7. 连续请求 3 次同一张图，第二次起 `cost_ms` 应显著下降（缓存生效）