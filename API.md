# 调用指南

## 一、启动服务

```
cd H:\qinglong\syandaV8
.venv\Scripts\python.exe run.py
```

默认监听 `0.0.0.0:15666`。改端口：

```
set PORT=15666
set HOST=0.0.0.0
```

或复制 `.env.example` 为 `.env` 后修改。

启动后自检：

```
curl http://127.0.0.1:15666/health
```

期望：`{"code":0,"message":"ok","data":{"service":"syandaV8","version":"D15","status":"running"}}`

## 二、接口一览

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/types` | 支持的题型列表 |
| GET | `/metrics` | 调用统计、缓存命中 |
| POST | `/solve` | **主接口**，单张识别 |
| POST | `/solve/retry` | 带重试的识别（`?attempts=3`） |
| POST | `/batch_solve` | 批量识别 |
| GET | `/docs` | Swagger 交互文档 |

## 三、请求格式

统一 POST JSON：

```json
{
  "type": 1003,
  "image": "<base64 字符串>",
  "gap_image": "<base64，滑动类才需要>",
  "extra": { }
}
```

| 字段 | 必填 | 说明 |
|---|---|---|
| `type` | 是 | 题型编号，见下表 |
| `image` | 是 | 主图 base64（不带 `data:image/...` 前缀也可以） |
| `gap_image` | 滑动类必填 | 缺口图 base64 |
| `extra` | 视类型 | 补充参数，见下表 |

## 四、26 型的参数

| 类型 | 名称 | extra | 返回 |
|---|---|---|---|
| 1001 | 英数混合 | — | `text` |
| 1002 | 纯数字 | — | `text` |
| 1003 | 纯字母 | — | `text` |
| 1004 | 极验三代滑动 | 用 `gap_image` | `distance` / `track` / `y` |
| 1005 | 极验三代选字 | `words: ["A","B"]` | `points[]` |
| 1006 | 极验三代选物 | `icons: [<base64>...]` | `points[]` |
| 1007 | 极验三代语序 | `phrase: "AWWA"` | `points[]`（按顺序） |
| 1008 | 极验三代空间推理 | `question`（可选） | `points[]` |
| 1009 | 旋转纠偏 | — | `angle` |
| 1010 | 极验二代三代通用 | 用 `gap_image` | `distance` / `track` |
| 1011 | 长滑块 | 用 `gap_image` | `total_distance` / `trajectory` |
| 1012 | 极验四代滑动 | 用 `gap_image` | `distance` / `track` |
| 1014 | 连连看 | `ques`（GT4 题目时） | 坐标 |
| 1015 | 极验四代选汉字 | `words: [...]` | `points[]` |
| 1016 | 极验四代点过 | `count: 3` | `points[]` |
| 1017 | 极验四代点图标 | `icons: [...]` | `points[]` |
| 1018 | 极验四代九宫格 | `positions: [3,8]` | `points[]` |
| 1019 | 极验三代九宫格 | `positions: [...]` | `points[]` |
| 1020 | 易盾滑动 | 用 `gap_image` | `distance` / `track` |
| 1021 | 易盾无感点过 | `count: 3` | `points[]` |
| 1022 | 易盾点字 | `words: [...]` | `points[]` |
| 1023 | 易盾点图标 | `icons: [...]` | `points[]` |
| 1024 | 描边画线 | — | `points` / `track` / `endpoints` |
| 1025 | 日期选择 | — | `x` / `y` |
| 1026 | 图文组合点选 | `hint`（可选，图内自带提示条时可省） | `points[]` |
| 1027 | 算术验证码 | — | `text` / `expression` |

## 五、Python 客户端

```python
import base64, httpx

BASE = "http://127.0.0.1:15666"

def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()

def solve(type_code, image_path, gap_path=None, **extra):
    payload = {"type": type_code, "image": b64(image_path)}
    if gap_path:
        payload["gap_image"] = b64(gap_path)
    if extra:
        payload["extra"] = extra
    r = httpx.post(f"{BASE}/solve", json=payload, timeout=60)
    return r.json()

# 纯字母
print(solve(1003, "captcha.png")["data"]["text"])

# 滑动
print(solve(1004, "bg.png", gap_path="gap.png")["data"]["distance"])

# 选字
print(solve(1005, "word.png", words=["A", "B", "C", "D"])["data"]["points"])

# 语序
print(solve(1007, "order.png", phrase="AWWA")["data"]["points"])

# 点过
print(solve(1016, "pass.png", count=3)["data"]["points"])
```

## 六、返回结构

```json
{
  "code": 0,
  "message": "ok",
  "type": 1003,
  "name": "纯字母",
  "data": { "text": "WHLE", "confidence": 0.98, "engine": "crnn63" },
  "conf": 0.98,
  "cost_ms": 143.7
}
```

点选类 `data.points` 是 `[{"x": 123, "y": 45}, ...]`，按点击顺序排列。

## 七、错误码

| code | 含义 | 处理 |
|---|---|---|
| `0` | 成功 | — |
| `-1` | 未知错误 | 重试 |
| `-100` | 不支持的题型 | 检查 `type` |
| `-101` | 参数缺失或非法 | 检查 `image` / `extra` |
| `-429` | 触发限流 | 降低频率或调 `RATE_LIMIT_PER_MINUTE` |
| `-504` | 推理超时 | 调大 `INFER_TIMEOUT`（默认 30000ms） |
| `-500` | 内部异常 | 看服务日志 |

## 八、注意事项

- **限流**：默认 120 次/分钟/IP，`.env` 里 `RATE_LIMIT_PER_MINUTE=0` 关闭
- **缓存**：相同图片 + 相同参数直接命中，上限 1000 条
- **首次调用慢**：模型预热，第一张可能 1-2 秒，之后 100-500ms
- **并发**：线程池执行，单进程够用；要更高吞吐起多个 worker
- **base64**：`data:image/png;base64,` 前缀可带可不带
- **图片格式**：png / jpg / webp 都可，内部自动解码
