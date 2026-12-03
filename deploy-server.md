# 服务器 Docker 部署 / 更新 / 回滚

镜像标签：`captcha-solver:d6-rel-f2c63d232cd39afe`
上一版标签：`captcha-solver:d6-rel-c1dcae596d81598f`（若已部署）

基础镜像固定 `python:3.12-slim`：`numpy==2.5.2` 只提供 cp312+ wheel，
换成 3.11 会退化为源码编译并失败。`opencv-python==5.0.0.93` 是 cp37 abi3，
3.12 可直接用。

## 一、首次部署

服务器上准备好独立包（解压 `rel-f2c63d232cd39afe-standalone.zip`）后：

```
cd rel-f2c63d232cd39afe-standalone
cp .env.example .env        # 按需改 PORT / RATE_LIMIT_PER_MINUTE
docker compose build
docker compose up -d
docker compose ps
curl -fsS http://127.0.0.1:15666/health
```

期望：`{"code":0,"message":"ok",...}`，`docker compose ps` 显示 `healthy`。

## 二、离线镜像（目标机不能联网 build 时）

在有 Docker 的机器上：

```
docker compose build
docker save captcha-solver:d6-rel-f2c63d232cd39afe | gzip > captcha-d6.tar.gz
```

传到服务器：

```
gunzip -c captcha-d6.tar.gz | docker load
docker run -d --name captcha-solver --restart unless-stopped \
  -p 15666:15666 -e HOST=0.0.0.0 -e PORT=15666 \
  -v "$PWD/logs:/app/logs" --memory 2g \
  captcha-solver:d6-rel-f2c63d232cd39afe
```

## 三、更新（保留旧镜像做回滚点）

```
docker tag captcha-solver:d6-rel-f2c63d232cd39afe captcha-solver:rollback-prev 2>/dev/null || true
docker compose build
docker compose up -d
sleep 20
curl -fsS http://127.0.0.1:15666/health
```

健康检查不通过就地回滚：

```
docker tag captcha-solver:rollback-prev captcha-solver:d6-rel-f2c63d232cd39afe
docker compose up -d --force-recreate
```

## 四、验收（部署后必跑）

```
docker compose exec captcha curl -fsS http://127.0.0.1:15666/health
docker stats --no-stream captcha-solver     # 期望内存 < 1.2 GB
docker compose logs --tail 50 captcha-solver
```

再用任意 1001/1002/1003 三张图打 `/solve`，code 必须为 0。

## 五、注意

- 端口默认 15666，与 `.env` 的 `PORT` 必须一致，否则 healthcheck 失败
- 启动预热约 30-60 秒，`start_period` 已设为 90s
- 内存上限 2g 足够（实测平台化在 1083 MB）
- 模型层在镜像内，不需要挂载 cnn/ 目录
