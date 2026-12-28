"""Summarize current checks with explicit provenance for retained results."""
import ast
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'logs/repair3_20261211'
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from solver.modelcheck import verify_models
    old = read(ROOT / 'logs/repair2_20261211/final2/results.json')
    current = read(RUN / 'final_affected/results.json')
    current_rows = [row for row in current['results'] if row['status'] != 'pending']
    assert len(current_rows) == 37 and all(row['status'] == 'passed' for row in current_rows)
    assert len(current['processes']) == 6
    assert all(p['exit_code'] == 0 and p['process_stopped'] for p in current['processes'])
    current_map = {r['case']['id']: r for r in current_rows}
    effective = []
    for row in old['results']:
        key = row['case']['id']
        item = dict(current_map.get(key, row))
        item['evidence_run'] = 'repair3/final_affected' if key in current_map else 'repair2/final2'
        item['rerun_this_round'] = key in current_map
        assert item['case'] == row['case']
        effective.append(item)
    regressions = [row['case']['id'] for row in effective if row['status'] != 'passed' and
                   next(r for r in old['results'] if r['case']['id'] == row['case']['id'])['status'] == 'passed']
    assert not regressions
    assert current['manifest_sha256'] == old['manifest_sha256']
    combined = dict(date='2026-12-11', version='D20.1', manifest_sha256=current['manifest_sha256'],
                    note='37 checks rerun this round; other 58 retained from repair2, not a new full evaluation.',
                    current_processes=current['processes'], results=effective)
    (RUN / 'effective_results.json').write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding='utf-8')

    dev = read(RUN / 'ocr_controls.json')
    previous_dev = read(ROOT / 'logs/repair2_20261211/ocr_controls.json')
    dev_before = {row['id']: row for row in previous_dev['cases']}
    dev_gains = [r['id'] for r in dev['cases'] if r['after'] == r['truth'] and dev_before[r['id']]['after'] != r['truth']]
    dev_losses = [r['id'] for r in dev['cases'] if r['after'] != r['truth'] and dev_before[r['id']]['after'] == r['truth']]
    assert not dev_losses
    tuning = read(RUN / 'holdout_ocr.json')
    sealed = read(RUN / 'sealed/holdout_ocr.json')
    overlap = read(RUN / 'overlap_controls.json')
    sealed_overlap = read(RUN / 'sealed/holdout_overlap.json')
    analysis = read(RUN / 'sealed/failure_analysis.json')
    registry = read(RUN / 'independent_registry_checks.json')
    assert len(registry) == 12 and all(r['matched'] for r in registry)
    assert not tuning['regressions'] and not sealed['regressions']
    parity = read(RUN / 'equivalence/results.json')
    assert len(parity['results']) == 4 and all(r['equivalent'] and all(
        c['verdict']['status'] == 'passed' for c in r['records']) for r in parity['results'])
    unit = read(RUN / 'unit_final.process.json')
    unit_text = (RUN / 'unit_final.log').read_bytes().replace(b'\0', b'').decode('utf-8', errors='replace')
    unit_match = re.search(r'Ran (\d+) tests', unit_text)
    assert unit['exit_code'] == 0 and unit_match and '\nOK' in unit_text

    frozen = read(ROOT / 'logs/repair_20261211/frozen_baseline_sha256.json')
    assert all(sha(row['Path']) == row['Hash'].lower() for row in frozen)
    fixtures = read(ROOT / 'tests/fixtures/capability_20261211/SHA256SUMS.json')
    assert all(sha(ROOT / name) == expected for name, expected in fixtures.items())
    backups = read(RUN / 'before/SHA256.json')
    assert all(sha(row['Path']) == row['Hash'].lower() for row in backups)
    locked_source = read(RUN / 'pre_sealed_source_sha256.json')
    assert all(sha(row['Path']) == row['Hash'].lower() for row in locked_source)
    ready, problems = verify_models()
    diff = subprocess.run(['git', '-c', 'core.whitespace=cr-at-eol', 'diff', '--check'],
                          cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
    assert ready and not problems and diff.returncode == 0
    for name in ('solver/clean_ocr.py', 'solver/engines/_text_overlap.py', 'tests/test_repair3.py',
                 'tools/report_repair3_20261211.py'):
        ast.parse((ROOT / name).read_text(encoding='utf-8-sig'), filename=name)
    records = [read(path) for path in RUN.rglob('*.process.json')]
    assert all(r['exit_code'] == 0 and r['process_stopped'] for r in records)
    all_current_processes = records + current['processes'] + parity['processes']
    peak = max(p.get('peak_job_memory_bytes', 0) for p in all_current_processes)

    categories = analysis['categories']
    summary = dict(date='2026-12-11', source_frozen_before_sealed=True,
        current_frozen_counts=dict(Counter(row['status'] for row in current_rows)),
        current_frozen_total=37, retained_previous_total=58,
        effective_counts=dict(Counter(row['status'] for row in effective)),
        frozen_regressions=regressions,
        development_ocr=dict(before=sum(r['after'] == r['truth'] for r in previous_dev['cases']),
            after=sum(r['after'] == r['truth'] for r in dev['cases']), total=len(dev['cases']),
            gains=dev_gains, regressions=dev_losses),
        new_then_tuned_ocr=dict(before=tuning['before'], after=tuning['after'], total=48,
            gains=tuning['gains'], regressions=tuning['regressions'], heldout=False),
        sealed_ocr=dict(before=sealed['before'], after=sealed['after'], total=48,
            gains=sealed['gains'], regressions=sealed['regressions'], failure_categories=categories),
        development_overlap=dict(passed=sum(r.get('overlay') and r.get('matched') for r in overlap), total=2),
        sealed_overlap=dict(passed=sum(r.get('matched', False) for r in sealed_overlap), total=6,
            negative_rejected=sum(r.get('rejected', False) for r in sealed_overlap if 'negative' in r),
            visible_ink_hits=sum(sum(r.get('visible_ink_hit', [])) for r in sealed_overlap)),
        unit_tests_passed=int(unit_match[1]), equivalence_scenes=4, equivalence_calls=16,
        independent_registry_calls=len(registry), bounded_checks=len(records), peak_memory_bytes=peak,
        ready=ready, readiness_problems=problems, fixture_files_verified=len(fixtures),
        frozen_hashes_unchanged=True, backup_hashes_verified=len(backups),
        diff_check_passed=diff.returncode == 0)
    (RUN / 'repair_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    residuals = read(ROOT / 'reports/REPAIR2_FAILURES_20261211.json')['frozen']
    failure_report = dict(date='2026-12-11', frozen_previous_evidence_retained=residuals,
        development_ocr_failures=[r for r in dev['cases'] if r['after'] != r['truth']],
        indistinguishable_glyph=read(RUN / 'ocr_probe.json')['ambiguity'],
        sealed_ocr_failures=analysis, next_steps=[
            '先修跨字体大小写仲裁：未见字体的高度参考与可信OCR冲突处理，避免直接扩模板迎合当前答案。',
            '窄末尾字符和复杂部件布局：检查分割拒绝原因，用另一批独立样本验证召回。',
            'O/0与I/l的图像证据不足时输出不确定性；完全相同像素不靠固定答案猜测。',
            '外部视觉权限和缺gap输入问题沿用原证据；配置或输入改变后再复验。'],
        prior_stability_limits='旋转冷启动、手势误差余量、重复字顺序和Linux字体域限制参见第二轮报告；本轮未扩大验证范围。')
    (ROOT / 'reports/REPAIR3_FAILURES_20261211.json').write_text(json.dumps(failure_report, ensure_ascii=False, indent=2), encoding='utf-8')
    report = f'''# D20.1 第三轮修复 · 2026-12-11

本轮改善干净OCR和遮挡字通用性。24张开发控制从18/24到{summary['development_ocr']['after']}/24，新增5张、原正确回退0；新生成并用于调试的48张从34/48到48/48。代码冻结后另一批48张、含未参与模板的字体，37/48到39/48，新增2张、原正确回退0。最后一批结果保留，未用其失败答案继续调参；不能据开发控制声称通用满分。

## 改动与验收

- OCR只对原有浅底、单行、近单色分支生效。窄桥粘连按投影谷切开，以字高和笔画保留作校验；内容共识只使用能由分割解释的读数。重排漏字时可采用一致的原图读数。
- 大小写加入原图点部件证据；通用系统字体匹配整行字体和字号，对候选字形设置绝对分数及margin，字高/基线再校正。字母入口禁止模板引入数字。I/l/1内容投票保持大小写归一化一致，模板相同则保留读数。没有图像答案、特设字符串或坐标。
- 遮挡字在检测框不足时补回颜色/深色连通候选，仍经过OCR、模板、唯一分配和拒绝门槛。落点若处于形态膨胀的灰边或白笔画，投影到最近的真实可见笔画。
- 两张原开发遮挡图从拒绝到匹配。六张新调试图与代码冻结后另六张均通过；最后六张18/18落点在正确目标的可见笔画内，顺序打乱仍按请求输出。两张负例拒绝。

## 冻结检查与验证口径

本轮重跑受影响的1001/1002/1003/1007/1022/1027，共37项真实ASGI /solve，37/37匹配，六个子进程exit0且结束。82项单元检查通过；4个实际场景16次推理，路径、bytes、裸Base64、Data URI结果及oracle一致；另12次独立样本走真实registry入口均通过。

原95项中的其余58项沿用第二轮证据，effective_results.json逐项记录来源；合并仍为90匹配、1失败、4外部依赖阻断。本轮没有重新声称全26类全量通过，也未重复探测未改变的VLM404/403配置。缺gap数值、外部视觉权限、旋转冷启动余量和手势容差余量仍待处理。

回归曾捕获HJkLs因I/l归一化大小写先后顺序导致票数打散，以及直接换落点使原遮挡字误差变大；均在最终37项中恢复，早期失败日志原样保留。

## 剩余失败

最后48张仍9张错误：大小写{categories.get('case_only', 0)}张、字符内容{categories.get('character_content', 0)}张、漏/多字{categories.get('missing_or_extra_characters', 0)}张。每张原图、真值、原/新答案、原图与重排两个OCR读数、分割状态均保留于sealed/failure_analysis.json；主要推进跨字体大小写、窄末尾字符与复杂部件布局。

原开发控制geglI仍未匹配：Arial28下l和I裁剪后的灰度像素完全相同，证据见ocr_probe.json。保留失败，没有写死答案或修改真值。任何有限离线检查均不能代表线上厂商提交成功率。

## 资源与完整性

串行、单逻辑CPU、below-normal、1536MiB Windows Job、禁GPU。当前检查峰值{peak / 1048576:.1f}MiB。111个fixture、3份冻结哈希、3份原始备份全部核对；源代码在最后一批验收前的哈希未变。就绪检查通过、git diff --check通过。修改前副本与每次命令日志位于logs/repair3_20261211；未安装、下载模型、训练、构建、部署或发布。

字体改进使用当前系统已有字体，缺字体时保留现有读数；Windows验证，Linux/容器未复验。最终进程/监听计数见final_checks.json。

复验命令（使用新输出目录）：

~~~powershell
& '.venv/Scripts/python.exe' -B tools/run_checks_bounded.py --log logs/repair3_recheck/unit.log --timeout 120 -- -m unittest discover -s tests -v
& '.venv/Scripts/python.exe' -B tools/evaluate_capability.py --types 1001,1002,1003,1007,1022,1027 --output-dir logs/repair3_recheck/frozen --memory-mb 1536 --timeout 180
& '.venv/Scripts/python.exe' -B tools/check_repair_input_equivalence.py --groups clean-ocr,overlap --output-dir logs/repair3_recheck/equivalence
~~~
'''
    (ROOT / 'reports/REPAIR3_D20_1_20261211.md').write_text(report, encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
