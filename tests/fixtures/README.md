# 固定回归样本

synthetic_ocr/ 是 2026-12-11 固定生成的8张数字图，包含标准答案、SHA-256及升级前的输出。
同一套模型原先准确识别6张，2张存在漏字。全部保留；默认回归比较升级前的输出，
--strict-answers 则要求8张全部符合标准答案。合成图的分数不代表真实验证码通过率。

真实样本按下面结构登记，再运行 tools/regression.py。建议每个题型和厂商先收集5至20例，
只收录已人工核对正确答案的样本。整个回归集最多200例、50 MiB；不保存大批训练素材。

~~~json
{
  "schema_version": 1,
  "cases": [
    {
      "id": "vendor-name-1002-001",
      "vendor": "实际厂商名",
      "source": "采集日期及来源说明",
      "truth_verified": true,
      "synthetic": false,
      "request": {"type": 1002},
      "files": {"image": "images/captcha.png"},
      "expected": [{"path": "data.text", "value": "图片实际答案"}]
    }
  ]
}
~~~

数值、列表、点坐标可通过 tolerance 设置容差。1021透传无正确图像答案，不进入准确率统计。
结果按题型、厂商和真实/合成来源分开报告，包含准确率、p50与p95耗时。

~~~bash
python tools/regression.py path/to/cases.json --validate-only
python tools/regression.py path/to/cases.json --base-url http://127.0.0.1:15666
~~~
