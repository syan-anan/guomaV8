# 2026-12-11 能力评测样本来源

这些输入只保存在本机，用于当前项目验证。图片和第三方标注不加入 Git。

- `cases/vendor/type/001` 原始来源：`https://raw.githubusercontent.com/jimmy-Smile-ltl/eg_captcha/main/cases/`。只取得16种固定场景的少量输入、meta/result/answer，未取得用于推理的 solved/annotated 输出。gesture 使用源 restored 图；curve 的 bg 角色本身就是 restored 图。元数据的审查状态与证据字段原样保留；多数不是服务端通过标签。源 README 声明文档 CC BY-NC-SA 4.0，厂商样本单独保留权利且禁止再分发。
- `amort`：Hugging Face `Amort/captcha_chinese_click_1`，default/train，row_idx=0..3，Apache-2.0。`objects.categories` 在每张图内把底部提示字与大图字框配对。按提示字框x坐标排序；裁取原图上方340px为场景、下方为提示，不从待测模型推导真值。train split 可能与旧模型训练素材重合，不能当严格留出集。
- `math`：Hugging Face `atalaydenknalbant/MathCaptcha10k`，default/train，row_idx=10..15，CC BY 4.0。数据卡明示为合成图。只有train split含真值；test的空标签未使用。可能与原模型训练素材重合。
- `generated`：固定种子20261211的Windows字体合成图、从上述原图裁取的场景/提示/图标，以及已知折线；不包装成真实验证码。原有 `../synthetic_ocr` 的8张数字图未重生成。

人工核对（观察原始输入，未依据本轮模型输出修改标签）：

1. 易盾面板依次为轮胎、U盘、电视；目标框分别 `[230,70,265,105]`、`[55,82,99,124]`、`[116,88,159,128]`。
2. 公交车九宫格命中3、4、5；当前VLM失败发生在识别结果产生之前。
3. 同色连线的源结果写“蓝”，但第一坐标`270,410`在绿色圆点上。原图蓝点是`90,410`与`410,410`，按原图修正测试oracle，源result/answer保持原样。
4. 图标参考裁剪去掉编号；极验3D图标和B站网点图标均按源顺序核对。
5. 旋转60度为源人工标注但尚未审查；曲线159px为已审图像拟合参考，缺服务器randomX，不能宣称线上验收成功。

滑块使用原图像素，容差5px；点选必须数量相同、顺序正确并落在标注框或固定半径内；曲线容差6px；手势要求端点及双向点到线距离均不超过15px；避障要求命中目标且半径10px的球不碰障碍框。所有原始真值、API响应、进程限制及诊断输出保存在项目 `logs/capability_20261211`。
