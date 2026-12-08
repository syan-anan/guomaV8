# syandaV8 D20 — 验证码识别服务（26 型 · 离线可跑）

## 这个项目是什么

一个**自托管的验证码识别 HTTP 服务**，覆盖 26 种常见验证码：文字 OCR、滑块拼图、文字/图标点选、九宫格、旋转校准、轨迹拖动、描边、算术题等。

- 全部模型与字形库随仓库分发，**clone 下来不需要联网下载权重**
- 单机 CPU 可跑，无需 GPU
- 统一 JSON 接口，返回坐标/距离/角度/文本，方便脚本直接消费

**适合**：自有系统自动化测试、授权渗透/红队靶场、自有账号登录流程、验证码算法研究。
**不适合**：未经授权的第三方系统、绕过他人安全机制、批量注册、刷量等（见文末免责声明）。

## 能力清单

| 编号 | 题型 | 输入 |
|---|---|---|
| 1001 | 英数混合 OCR | `image` |
| 1002 | 纯数字 OCR | `image` |
| 1003 | 纯字母 OCR | `image` |
| 1004 | 极验三代滑动 | `image` + `gap_image` |
| 1005 | 三代文字点选 | `image` + `extra.words` |
| 1006 | 三代图标点选 | `image` + `extra.icons` |
| 1007 | 三代语序点选 | `image` + `extra.phrase` |
| 1008 | 三代空间推理 | `image`（可选 `extra.question`） |
| 1009 | 旋转校准 | `image`（+ `gap_image` 作为可旋转件） |
| 1010 | 极验通用滑动 | `image` + `gap_image` |
| 1011 | 长滑块 | `image` + `gap_image` |
| 1012 | 四代滑动 | `image` + `gap_image` |
| 1014 | 消消乐 | `image`（可选 `extra.ques`） |
| 1015 | 四代选汉字 | `image` + `extra.words` |
| 1016 | 四代点过 | `image` + `extra.count` |
| 1017 | 四代点图标 | `image` + `extra.icons` |
| 1018 | 四代九宫格 | `image` + `extra.positions` |
| 1019 | 三代九宫格 | `image` + `extra.positions` |
| 1020 | 易盾滑动拼图 | `image` + `gap_image` |
| 1021 | 易盾无感 | 透传（无图挑战） |
| 1022 | 易盾点字 | `image` + `extra.words` |
| 1023 | 易盾点图标 | `image` + `extra.icons` |
| 1024 | 描边/沿轨 | `image` |
| 1025 | 轨迹拖动 | `image` + `extra.kind` / `extra.color` |
| 1026 | 图文组合点选 | `image` + `extra.icons` / `extra.words` / `extra.positions` |
| 1027 | 算术验证码 | `image` |

## 目录结构

```
api/             HTTP 层（FastAPI）
solver/          识别引擎与注册表
solver/engines/  各题型实现
cnn/             模型与路由 json（onnx / pt / npz / safetensors）
__cache/         字形库与 DINOv2 回退权重
vendor/          文字检测/识别依赖（text_select）
deploy/linux/    Linux Docker 部署套件
reports/         评测记录与交付清单
run.py           启动入口
config.py        端口/超时/限流配置
```

## 快速开始

### 1. 环境

- Python **3.12+**
- 内存 ≥ 4 GB（1009/1006 会加载 CLIP + DINOv2）
- 首次 `pip install` 约 1.1 GB（含 CPU 版 torch）

### 2. 安装

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. 启动

```bash
python run.py          # 默认 0.0.0.0:15666
```

### 4. 验证

```bash
curl http://127.0.0.1:15666/health
# {"code":0,"message":"ok","data":{"service":"syandaV8","version":"D20","types":26,"status":"running"}}

curl http://127.0.0.1:15666/ready
# {"ready":true,"version":"D20","problems":[]}
```

### 5. 第一个识别请求

```python
import base64, json, urllib.request

b64 = base64.b64encode(open("captcha.png", "rb").read()).decode()
body = {"type": 1002, "image": b64}
req = urllib.request.Request(
    "http://127.0.0.1:15666/solve",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=60) as r:
    print(json.loads(r.read().decode()))
# {"code":0,...,"data":{"text":"834721",...}}
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/ready` | 就绪检查（模型缺失返回 503） |
| GET | `/types` | 26 型清单与参数 |
| GET | `/metrics` | 请求计数、平均耗时、ok_rate |
| POST | `/solve` | 主识别接口 |
| POST | `/solve/retry?attempts=3` | 多尺度重试，取最高置信度 |
| POST | `/batch_solve` | 批量（≤50） |
| POST | `/apiv1/ocr` | 表单式 OCR（image, type） |
| POST | `/apiv1/slide` | 表单式滑块（bg, gap） |

`image` / `gap_image` 接受 base64、`data:image/...;base64,` 或本地路径。

### 响应结构

```json
{
  "code": 0,
  "message": "ok",
  "type": 1004,
  "name": "极验-三代滑动",
  "data": {"distance": 121, "y": 70, "track": [...], "confidence": 0.97},
  "conf": 0.97,
  "cost_ms": 213.8
}
```

- `code`：0 成功，-2 参数/引擎错误，-101 参数缺失，-429 限流，-504 超时
- 点选：`data.points[{x,y}]`
- 单点：`data.x/data.y`
- 旋转：`data.angle`
- 长滑块：`data.trajectory` + `data.total_distance`
- 描边：`data.moveX`

### 各题型常用参数

| 参数 | 题型 | 说明 |
|---|---|---|
| `extra.words` | 1005/1015/1022 | 目标文字数组，如 `["A","7","D"]` |
| `extra.icons` | 1006/1017/1023 | 目标图标 base64 数组 |
| `extra.phrase` | 1007 | 目标短语 |
| `extra.positions` | 1018/1019/1026 | 九宫格格位编号 |
| `extra.count` | 1016/1021 | 需要点击的数量 |
| `extra.kind` / `extra.color` | 1025 | 轨迹类型/颜色 |
| `extra.target` | 1026 | 目标描述（可选 VLM） |

## 常见用法

**滑块**：拿 `data.distance` 做横向位移；`data.track` 是带抖动的轨迹，可直接回放。

**点选**：按 `data.points` 顺序点击；坐标基于原图，无需缩放。

**九宫格**：`extra.positions` 传 1–9 的格位编号，返回对应中心坐标。

**旋转**：返回 `data.angle`；不同厂商方向约定不同，引擎已按 vendor 处理。

**超时建议**：滑块/OCR 10–30s；1016/1018/1019 走 VLM 逐格，建议 ≥60s；1009 首次加载 10–12s。

**限流**：默认 120 请求/分钟/IP，超了返回 `-429`。

## Docker（Linux）

```bash
cd deploy/linux
./build.sh thin        # 镜像约 182 MB
./up.sh thin           # 首次启动会装依赖到挂载卷
./smoke.sh
```

- thin：镜像 182 MB，`venv` 在宿主机 `deploy/linux/venv`
- full：`./build.sh full`，依赖打进镜像（约 1.1 GB），适合离线服务器
- `cnn/`、`solver/`、`vendor/`、`__cache/` 均以挂载方式提供

## 实测成绩（D20 账本）

判定线：`n>=20` 且 `>=85%`，真实素材/厂商判定。

| 编号 | 题型 | n | 通过率 |
|---|---|---:|---:|
| 1001 | 英数混合 | 300 | 95.3% |
| 1002 | 纯数字 | 166 | 97.6% |
| 1003 | 纯字母 | 300 | 95.3% |
| 1004 | 极验三代滑动 | 212 | 100% |
| 1005 | 三代选字 | 36 | 91.7% |
| 1006 | 三代选物 | 95 | 87.4% |
| 1007 | 三代语序 | 22 | 95.5% |
| 1008 | 三代空间推理 | 100 | 94.0% |
| 1009 | 旋转滑块 | 36 | 88.9% |
| 1010 | 极验通用滑动 | 24 | 100% |
| 1011 | 长滑块 | 32 | 100% |
| 1012 | 四代滑动 | 212 | 100% |
| 1014 | 消消乐 | 25 | 100% |
| 1015 | 四代选汉字 | 22 | 90.9% |
| 1016 | 四代点过 | 24 | 91.7% |
| 1017 | 四代点图标 | 95 | 87.4% |
| 1018 | 四代九宫格 | 24 | 95.8% |
| 1019 | 三代九宫格 | 23 | 91.3% |
| 1020 | 易盾滑动 | 32 | 100% |
| 1021 | 易盾无感 | — | 透传 |
| 1022 | 易盾点字 | 58 | 94.8% |
| 1023 | 易盾点图标 | 34 | 91.2% |
| 1024 | 描边画线 | 48 | 87.5% |
| 1025 | 轨迹拖动 | 36 | 97.2% |
| 1026 | 图文组合 | 64 | 96.9% |
| 1027 | 算术验证码 | 40 | 100% |

25/26 达标；1021 是行为风控，不出图、无点击目标，服务直接透传。
各行按各自 cohort 统计，不同来源素材不可直接横比；1015 的易盾「增强碎片」变体单独为 64%，不在标准口径内。

## 排错

| 现象 | 原因/处理 |
|---|---|
| `/ready` 返回 503 | 模型缺失或 0 字节，检查 `cnn/` 挂载 |
| `code:-2 missing positional argument` | 该题型参数没传（1005/1006/1007/1018/1019） |
| `code:-101` | 参数格式错误，检查 base64/extra |
| `-429` | 触发限流，降低频率或分 IP |
| 1009 首次很慢 | 加载 CLIP+DINOv2，之后正常 |
| 1016/1018/1019 超时 | VLM 逐格，调大客户端 timeout |
| PowerShell 传大 base64 失败 | 用 `[Text.Encoding]::UTF8.GetBytes($json)` 或 curl/python |

## 模型说明

- `cnn/rot1009_clip_visual_fp16.pt` 单文件 167 MB，超过 GitHub 100 MB 限制，仓库以 `part00`/`part01` 分发；引擎首次用到时自动拼接到 `__cache/models/joined/`
- `__cache/models/dinov2_s14` 是 1009 的回退权重，主权重存在时不会用到
- `.env` 为本地配置，不入库

## 许可证

见 [LICENSE](LICENSE)。

## 免责声明

本项目仅用于**学习研究、安全教学、授权测试与自有系统集成**。

1. 不得用于任何未经授权的第三方系统、网站或应用；
2. 不得用于绕过他人安全机制、批量注册、刷量、薅羊毛、诈骗或其他违法用途；
3. 使用者应确保对目标系统拥有明确授权，并自行承担因使用本项目产生的一切法律责任；
4. 模型与样本来自公开数据集、自建合成数据及自有环境采集，不含第三方隐私数据；
5. 作者不对识别结果的准确性、可用性作任何担保，亦不承担任何直接或间接损失；
6. 如权利人认为本项目内容侵犯其权益，请联系删除。

**使用本项目即表示你已阅读并同意上述条款。**
