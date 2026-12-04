# PLAN_TURNSTILE_TLS — 风控/Risk-Control 型验证码工作线（排期占位）

> 状态：**未开工**。本文件只是计划，不代表任何实现已存在。
> 建档：2026-10-18，由 ddddocr 侧会话写出；用户指令明确「等那边做完了再做这个」。
> 本文件**不改动本仓库任何代码、配置、模型或接口**，也不进入 git 提交（保持 untracked）。

---

## 0. 一句话目标

在**自有测试页 + 自有出口链路**上，把「Cloudflare Turnstile + TLS/浏览器指纹」这一类 **token 型风控**打通，
做成 guomaV8 之外的一条独立能力线（可选并入服务），并且**完全不触碰现有 19 题型**。

---

## 1. 为什么它不在现有能力面内（依据，全部可回溯）

现有 guomaV8（本仓库，VERSION=D7）= **OCR / 图像识别服务**：
输入 base64 图片，输出字符串或坐标；19 题型覆盖 字符 OCR(1001/1002/1003) / 极验三代与四代 滑块·点选 / 易盾无感 等。

Turnstile **不是图像识别问题**：
- 它给的是 pass/fail **token**，判定发生在 Cloudflare 服务端；
- 需要同时满足 TLS/JA3-JA4 指纹、HTTP2 指纹、真实浏览器 JS 环境、Canvas/WebGL/字体指纹、行为信号、出口 IP 信誉；
- OCR 再准 1 个点也不影响它。

仓库资产盘点（2026-10-18 全库扫描结论）：

| 项 | 现状 |
|---|---|
| Turnstile 实现 | **0** |
| TLS 指纹伪造代码 | **0**（`ja3`/`ja4` 只作为样本标签字符串出现在 ddddocr 侧的 reports 里） |
| `curl_cffi` / `tls_client` / `impersonate` 生产代码 | **0**（仅第三方参考目录出现） |
| 浏览器自动化 | 仅 ddddocr 侧一个截图脚本，且 `os.chdir` 指向 syandmV8（非本仓） |
| 相关评估结论 | ddddocr 侧 `V8测评.md:389`：Cloudflare Turnstile = JS逆向Token，JS环境伪造+Token生成，5-7天，预期 **60%** |

结论：这是**新工作线**，不是 OCR 线的增量。

---

## 2. 验收口径（先定义，禁止自欺）

| 层级 | 判据 | 备注 |
|---|---|---|
| L1 指纹自检 | 请求指纹（JA3/JA4/ALPN/HTTP2 设置）与本地真实 Chrome 的 diff 为空 | 确定性，可自动化 |
| L2 token 获取 | 自有测试页连续 **N=50** 次成功拿到 token | 需真实浏览器或高仿真 |
| L3 服务端通过 | token 提交自有后端，连续 50 次被接受 | **真正的 oracle** |
| L4 稳定性 | 24h 断点重试下的通过率曲线 | 风控会漂移，必须带时间戳与 IP 记录 |

硬性要求：
- 所有数字必须落盘（`logs/turnstile_*.json`），**禁止凭印象报数**；
- **不接受**「单次跑通」当验收；
- 每个失败样本必须归因到具体分支（token 格式 / IP 不一致 / UA 不一致 / 指纹不一致 / secret 不匹配 / 限速）。

---

## 3. 前置条件 checklist（缺一不可，备齐再动手）

- [ ] **自有可测靶场**：自己的域名 + 自己部署的 Turnstile widget（sitekey / secret 自己持有）。这是唯一合规且可复现的靶场。
- [ ] 一台能跑 **headed Chrome** 的机器（现有 RTX 3050 Ti 那台够用）。
- [ ] **住宅代理**出口 ≥1 条且可固定 —— 数据中心 IP 在 Turnstile 上基本必挂。
- [ ] Python 3.11 venv + `curl_cffi` / `tls-client` / `playwright` / `httpx` / `mitmproxy` / `loguru`。
- [ ] 打码平台兜底账号（既给 60% 上限做对照，也给生产可用性兜底）。
- [ ] 抓包与逆向环境：Chrome DevTools 可设断点、`mitmproxy` 自签 CA 可解密本机流量。

---

## 4. 阶段划分

### P0 · 指纹基座（1–1.5 天）
**目标**：让「非浏览器请求」在网络层看起来像真 Chrome —— Turnstile 的第一道门。

交付：
- `solver/fingerprint/tls_profile.py`：封装 `curl_cffi` 的 `impersonate="chrome"`，并支持 `tls-client` 做 JA3 覆盖
- `bench_tool/fingerprint_check.py`：对 `tls.browserleaks.com/json` 或自建 echo 服务比对 JA3/JA4/ALPN/HTTP2 设置，输出 diff

退出判据：JA3/JA4 与本地真实 Chrome **diff 为空**，落盘 `logs/fingerprint_check_*.json`

### P1 · 浏览器环境与指纹注入（1.5–2 天）
**目标**：浏览器不被 Turnstile 的 JS 层一眼判定为 bot。

交付：
- `solver/fingerprint/browser_env.py`：Playwright 启动 + CDP 注入
  （`navigator.webdriver`、WebGL vendor/renderer、Canvas 噪声、fonts、plugins、languages、timezone、hardwareConcurrency、deviceMemory、WebRTC 泄漏关闭）
- `bench_tool/env_selftest.py`：12 项指纹自检表，逐项报告「是否被判 headless」

退出判据：自检表 12/12 通过
风险：`--headless=new` 明显好于旧 headless，但 Canvas/WebGL 特征仍可能被区分 → 需真实 GPU 或软件渲染特征对齐。

### P2 · Turnstile 流程逆向（2–3 天，核心）
**目标**：搞清「拿到 token」的最小充分条件。

任务：
1. 抓包拆解 `/cdn-cgi/challenge-platform/...` 的脚本加载链与 `cf_clearance` 的获取条件
2. 定位 widget 参数：`sitekey` / `action` / `cdata` / `ray` / `cf_chl_opt`
3. **判定分支**：managed / non-interactive / interactive-only
   —— 只有 **non-interactive** 才可能纯自动化；interactive（点勾选框 + 行为）需真人或高保真行为仿真
4. token 生命周期：TTL、是否绑定 IP/UA/时间窗、能否跨请求复用

交付：
- `docs/turnstile_flow.md`（时序图 + 每个参数的来源与生成位置）
- `solver/turnstile/minimal.py`：最少代码路径拿 token（浏览器版）

退出判据：自有测试页连续 50 次拿到 token（L2）
**诚实预期**：non-interactive 场景约 60–80%；interactive 场景不建议自研。

### P3 · 服务端通过性（1 天）
**目标**：token 真的被服务端接受（L3）。

交付：`bench_tool/turnstile_passk.py`，50 次串行 + 失败归因分类
退出判据：≥45/50；失败样本归因完整

### P4 · 服务化（1 天）
**目标**：成为可调用能力，且**不破坏现有接口契约**。

- 新增 type `2001`（Turnstile 取 token）：入参 `{sitekey, url, action, cdata}`，出参 `{token, ttl, cost_ms}`
- 新增 type `2002`（TLS 指纹自检）：入参 `{target}`，出参 `{ja3, ja4, alpn, diff}`
- **不要**改动 `/solve` 现有 19 题型的字段语义；新题型走独立路由（如 `/solve_browser`）或 `type>=2000` 分支，避免与 base64 图片语义混在一起
- 依赖隔离：单独 `requirements-turnstile.txt`（playwright 体积大，别塞进主镜像）

退出判据：现有 19 题型回归 **0 变化**（用 ddddocr 侧 19x100 基准做前后对照）；新题型在自有站点达标

### P5 · 稳定性与漂移对抗（持续）
- 24h 断点重试曲线、成功率随时间的衰减
- 备选路径：真实指纹浏览器 / 打码平台兜底 / 换出口 IP
- 交付 `logs/turnstile_stability_*.json`

---

## 5. 相邻题型（同一条线，可顺带做）

| 题型 | 现状 | 本线可复用资产 |
|---|---|---|
| 腾讯防水墙 TCaptcha（1027） | 只有路线图条目，无实现无样本 | P1 浏览器环境 + ddddocr 的 slide 引擎 |
| hCaptcha（1034） | 路线图 P2，预期 75% / 2 天 | P1 环境 + 点选/YOLO 骨架 |
| reCAPTCHA v3 / DataDome / PerimeterX | 未评估 | P0 TLS 指纹基座直接复用 |

---

## 6. 资源与预算

- 人力：单人 **6–8 个工作日** 到 L3（与 `V8测评.md` 的 5–7 天估算一致）
- 现金：住宅代理 + 打码平台兜底（按量）
- 机器：1 台可跑 headed Chrome（现有机器够）

---

## 7. 风险与红线

- **服务端判定，无本地确定性**：Turnstile 随版本、IP 信誉、行为模型漂移。任何通过率都必须带时间戳与 IP 记录。
- **interactive 场景不承诺自动化**。
- **禁止**在第三方真实站点做压力测试；靶场只用自己的站点。
- **禁止**把 token 能力做成对外公共接口（会被人拿去刷别人的站）。
- **与 OCR 主线物理隔离**：不改 ddddocr 侧 `solver/crnn63_ocr.py`、不动 `cnn/*.onnx`、不动 `cnn/crnn63_d657pw_c6_route.json` 与 `current_best.json` 的晋级流程。

---

## 8. 开工前置（等 OCR 主线收尾）

- [ ] ddddocr 主线：D6.57-C8 补测 real19 → 6.4 晋级授权拍板 → `best_unpromoted` 落地
- [ ] 本计划只作排期占位；启动时从 **P0** 开始，按 P0→P5 顺序推进，每阶段落盘一次

---

## 9. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-10-18 | 建档（排期占位，无实现）。 |