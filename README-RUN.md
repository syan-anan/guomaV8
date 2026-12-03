# Captcha Solver — 独立运行包

版本：D6 / release `rel-c1dcae596d81598f`（最终冻结版）

## 一、这是什么

完整可运行的验证码识别服务，自带 73 个模型文件与全部推理代码，
不依赖主训练工程、不依赖外部路径、不联网下载权重。

## 二、环境要求

- **Python 3.12（必须）** —— numpy 2.5.2 只发布 cp312 及以上 wheel，
  3.10/3.11 会退化为源码编译并大概率失败
- 磁盘：解压后约 690 MB，另需 venv 约 400 MB
- 内存：常驻约 1.1 GB（与原版 60k 长稳实测一致）
- 不需要 GPU，纯 CPU 推理

## 三、启动

Windows：

```
powershell -ExecutionPolicy Bypass -File .\start.ps1
```

Linux / macOS：

```
chmod +x start.sh && ./start.sh
```

已装过依赖想直接起：

```
.\start.ps1 -NoInstall
./start.sh --no-install
```

服务默认监听 `0.0.0.0:15666`，可用 `.env` 覆盖（复制 `.env.example` 改名）。

## 四、接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/types` | 支持的题型 |
| POST | `/solve` | 单张识别，JSON：`{"type":1003,"image":"<base64>"}` |
| POST | `/batch_solve` | 批量识别 |
| GET | `/docs` | Swagger |

示例：

```
curl -X POST http://127.0.0.1:15666/solve \
  -H "Content-Type: application/json" \
  -d '{"type":1001,"image":"<base64>"}'
```

## 五、自检

```
curl http://127.0.0.1:15666/health
```

期望返回 `{"code":0,"message":"ok",...,"version":"D6"}`。

## 六、能力边界（实测）

| 类型 | 通过率 |
|---|---|
| 1001 英数混合 | 86.4 exact / 93.7 cf |
| 1002 纯数字 | 100 |
| 1003 纯字母 | 89.0 exact（实皮肤 472 张） |
| 1004/1008/1010/1012/1016/1018-1021 | 100 |
| 1005/1015/1022 | 95 |
| 1006/1017/1023 | 98 |
| 1007/1027 | 99 |
| 1026 图文组合点选 | 0（无独立引擎，未覆盖） |

## 七、目录

```
run.py                    启动入口
config.py                 全局配置
api/                      FastAPI 服务
solver/                   19 型求解器 + engines/
cnn/                      73 个模型文件与路由 json
requirements-runtime.txt  运行时依赖
```
