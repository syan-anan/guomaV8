"""Create the repair comparison without modifying frozen inputs or the original audit."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'logs/repair_20261211'
REPORTS = ROOT / 'reports'


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cause(row):
    case_id, code = row['case']['id'], row['body']['code']
    if code == -502:
        return ['VLM-03'], 'Responses适配已生效；当前配置的上游返回HTTP404 cc_switch_upstream_error，models列表为空。', '保留当前代理；待可用图像模型端点后先探针，再重跑四条语义入口。'
    if case_id.startswith(('1001_', '1002_', '1003_')):
        return ['OCR-13'], '原始CRNN字符、大小写或长度已错；1003后置强制大写问题已修。', '检查CTC重复/空白帧和字形域，建立独立真实留出后决定模型训练。'
    if 'bilibili' in case_id:
        return ['ICON-11'], '模板板median47.7不匹配；像素无峰、目标检测无召回，回退legacy_icon第三点误配86.9px。', '增加网点图标候选召回、去网点及同形负例；保持一对一分配，不硬凑第三点。'
    if case_id == '1007_infer_phrase':
        return ['ORDER-07'], '自然语序仍产生8点且重复；结果契约现已拒绝，提供phrase的对照已通过。', '补字符证据与自然成语候选的一对一分配；与已提供phrase分开评分。'
    if case_id == '1011_no_gap_boundary':
        return ['SLIDE-10'], '缺少gap，原静默10px已删除；现返回-101，冻结答案oracle仍计未求出。', '调用方提供gap；若未来实现无gap估计，需单独可观察的距离证据。'
    if case_id == '1022_yidun_overlap':
        return ['TEXT-12'], '重叠汉字定位和顺序均未匹配；当前三个点误差170.4/176.2/114.0px。', '分层分割与遮挡识别，核对暴露笔画锚点；扩独立重叠样本。'
    if case_id == '1025_gesture':
        return ['TRACK-08'], '手势端帽与中心线偏移：端点18.3px、路径39.3px，阈值均15px。', '约束端帽和中心线联合追踪；已试局部填洞无收益，未并入推理。'
    raise ValueError('unmapped residual: ' + case_id)


def main():
    baseline = read('logs/capability_20261211/results.json')
    final = read('logs/repair_20261211/final/results.json')
    old = {row['case']['id']: row for row in baseline['results']}
    new = {row['case']['id']: row for row in final['results']}
    assert len(new) == len(old) == 95 and set(new) == set(old)
    assert final['manifest_sha256'] == baseline['manifest_sha256']
    assert all(new[key]['case'] == old[key]['case'] for key in old)
    frozen = read('logs/repair_20261211/frozen_baseline_sha256.json')
    frozen_checks = [{'path': entry['Path'], 'unchanged': digest(Path(entry['Path'])) == entry['Hash'].lower()}
                     for entry in frozen]
    assert all(entry['unchanged'] for entry in frozen_checks)
    fixtures = read('tests/fixtures/capability_20261211/SHA256SUMS.json')
    fixture_errors = [path for path, expected in fixtures.items() if digest(ROOT / path) != expected]
    assert not fixture_errors
    gains = [key for key in new if new[key]['status'] == 'passed' and old[key]['status'] != 'passed']
    losses = [key for key in new if new[key]['status'] != 'passed' and old[key]['status'] == 'passed']
    rejected = [key for key in new if old[key].get('body', {}).get('code') == 0 and
                new[key]['body']['code'] != 0 and new[key]['status'] != 'passed']
    main_domains = {'public-real', 'synthetic', 'public-synthetic-train-split'}
    def counts(rows):
        return dict(Counter(row['status'] for row in rows))
    equivalence = read('logs/repair_20261211/equivalence/results.json')
    slide = read('logs/repair_20261211/equivalence_slide/results.json')
    parity = [row for row in equivalence['results'] if row['case_id'] != '1004_geetest_slide'] + slide['results']
    assert len(parity) == 11 and all(row['equivalent'] for row in parity)
    parity_processes = [row for row in equivalence['processes'] if row['group'] != 'slide'] + slide['processes']
    assert all(row['exit_code'] == 0 and row['process_stopped'] for row in parity_processes)
    residuals = []
    for key, row in new.items():
        if row['status'] == 'passed':
            continue
        ids, reason, next_step = cause(row)
        residuals.append({'case_id': key, 'type': row['case']['type'], 'status': row['status'],
            'optimization_ids': ids, 'cause': reason, 'next_step': next_step,
            'input': row['case'], 'oracle': row['case']['oracle'], 'measure': row.get('measure'),
            'actual': row['body'], 'baseline_status': old[key]['status'],
            'evidence': 'logs/repair_20261211/final/results.json#' + key})
    per_type = []
    for code in sorted({row['case']['type'] for row in new.values()}):
        before = [row for row in old.values() if row['case']['type'] == code]
        after = [row for row in new.values() if row['case']['type'] == code]
        per_type.append({'type': code, 'total': len(after), 'before': counts(before), 'after': counts(after)})
    main_before = [row for row in old.values() if row['case']['domain'] in main_domains]
    main_after = [row for row in new.values() if row['case']['domain'] in main_domains]
    sources = []
    for folder in ('api', 'solver', 'vendor/text_select/src', 'tests', 'tools'):
        sources.extend((ROOT / folder).rglob('*.py'))
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(sources)}
    processes = final['processes']
    assert len(processes) == 26 and all(row['exit_code'] == 0 and row['process_stopped'] for row in processes)
    summary = {'date': '2026-12-11', 'version': final['version'],
        'manifest_sha256': final['manifest_sha256'], 'baseline': counts(old.values()),
        'final': counts(new.values()), 'main_baseline': counts(main_before), 'main_final': counts(main_after),
        'gained_ids': gains, 'regressed_ids': losses, 'new_explicit_rejection_ids': rejected,
        'wrong_success_count': sum(row['status'] == 'failed' and row['body']['code'] == 0 for row in new.values()),
        'per_type': per_type, 'equivalence_cases': parity, 'equivalence_processes': parity_processes,
        'frozen_checks': frozen_checks, 'fixture_files_checked': len(fixtures), 'fixture_errors': fixture_errors,
        'peak_job_memory_bytes': max(row['peak_job_memory_bytes'] for row in processes),
        'summed_type_process_elapsed_s': round(sum(row['elapsed_s'] for row in processes), 2),
        'source_sha256': hashes}
    (RUN / 'repair_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    residual_report = {'date': '2026-12-11', 'version': final['version'], 'inference_changed': True,
        'manifest_sha256': final['manifest_sha256'], 'failures': residuals}
    (REPORTS / 'REPAIR_FAILURES_20261211.json').write_text(
        json.dumps(residual_report, ensure_ascii=False, indent=2), encoding='utf-8')
    table = '\n'.join(f"| {row['type']} | {row['before'].get('passed', 0)}/{row['total']} | "
        f"{row['after'].get('passed', 0)}/{row['total']} | {row['after'].get('dependency-blocked', 0)} |"
        for row in per_type)
    remaining_table = '\n'.join(f"| {row['case_id']} | {row['actual']['code']} | {row['cause']} |" for row in residuals)
    peak_mib = summary['peak_job_memory_bytes'] / 1024 ** 2
    text = f'''# D20.1 优化修复验收 · 2026-12-11

本地26类、同一95项冻结检查由39项匹配提升到71项，新增32项、原39项全部保留；20项未匹配、4项VLM依赖阻断。主检查78项由28项提升到58项，剩16项不匹配和4项阻断。两种口径均未删除失败、修改答案或放宽容差。原始评测和本次报告分别保留。

## 验证范围

95项只有50个不同主图，多别名与编码对照复用输入；78项主检查包括合成OCR、公开真实图与公开train split。71/95是这个小型离线集合的真值匹配数，不能外推线上通过率。所有调用经过真实FastAPI /solve的ASGI参数、推理池和响应层，没有mock模型，也未向厂商提交。旋转标注仍review pending；曲线缺少服务器randomX；手势只测已还原图。

## 已落地的修复

- 输入：统一img/bg/gap/aux/prompt_img/icons为原编码bytes；兼容路径、bytes、bytearray、memoryview、裸Base64和Data URI；修透明图在RGB/灰度下的白底合成。vendor loader兼容裸Base64。
- 结果：按题型检查空答案、重复/缺点、非法坐标与数量；失败保留engine及原因且不入成功缓存；保留1021明确pass-through。契约只查结构，18项外形合理的错误答案仍code0，未声称已能判定所有错误。
- OCR：1003清洗/投票及旧融合保留原大小写；aBcDe修复，原大写对照3/3保留；其余5张混合大小写原始识别仍错。
- 提示图：从像素投影分割与计数，再按提示顺序匹配；1005/1015各5/5，1022同源5/5，1026提示子集5/5。未知数量不读取真值；显式提示失败不被弱回退掩盖。
- 路由：有question先走空间理解，灰色数字4命中(40,117)；提供phrase的语序对照通过，自然成语推断仍拒识。
- 旋转与图标内存：仅构建CLIP视觉塔、meta/mmap加载权重、批次2；旋转实际执行1009_ens2_i，65.5°对参考60±6；本次全量峰值{peak_mib:.1f}MiB。图标同等答案下由约1.53GiB降到约1.04GiB。
- 轨道/描边：端帽约束拟合得到moveX159.0；描边输出完整骨架路径，双向路径误差2.12px，阈值10px；空白图不构造路径。
- 避障：检测障碍、按球半径膨胀后A*规划；目标误差1.12px、最小间距14px，满足10px半径。手势分割仍未修复。
- 长滑块：缺gap返回-101，移除10px占位；真实检测距离0仍合法。该拒识不算答案匹配。
- VLM：兼容Responses图像协议与原Chat协议，停用Chat时自动迁移；当前上游仍HTTP404 cc_switch_upstream_error，models列表为空，四语义题保留-502。未改代理配置或替换positions答案。
- 图标诊断：记录实际legacy_icon回退，避免显示为plate成功；B站模板板median47.7、像素无峰、检测无目标，第三点仍误配86.9px。

## 按类型结果

下表包含对照；阻断也计入总数。

| 类型 | 修复前匹配/总数 | 修复后匹配/总数 | 当前依赖阻断 |
|---|---:|---:|---:|
{table}

两项从错误成功改为明确拒识：1007_infer_phrase(-2重复点)、1011_no_gap_boundary(-101缺gap)。它们仍计失败，不混入32项新增匹配。剩18条code0不匹配主要由OCR、同一B站图多别名、重叠字和手势造成。

## 测试与资源

58项unittest全部通过，涵盖API错误/缓存/超时、输入透明度/编码、大小写、空间路由、障碍间距、空白图、提示计数和协议迁移。另11个实际场景、44次推理比较路径/bytes/裸Base64/Data URI；答案投影全部一致。B站与手势在四种输入下同样答错，因此编码一致不等于识别正确。滑块轨迹含随机抖动，比较检测距离与有效性，不要求轨迹逐点一致；初版检查曾把端点随机0.17px差异误判，已保留记录并仅重跑slide。

最终全量26个子进程均exit0并退出，累计进程时间{summary['summed_type_process_elapsed_s']}秒，峰值{summary['peak_job_memory_bytes']:,}bytes（{peak_mib:.1f}MiB）。保持单逻辑CPU、below-normal、1536MiB配置预算，未触发全量进程超时或内存退出。未训练、未安装、未启动GPU、Docker、监听服务或watcher；未部署或发布。

冻结baseline/cases/哈希索引均未变，逐一检查{len(fixtures)}个fixture文件通过。保留既有D20.1未提交变更，本轮编辑前副本见logs/repair_20261211/before及before_final。最终进程与源码检查见logs/repair_20261211/final_checks.json。

## 剩余失败与下一步

| 检查ID | code | 当前原因 |
|---|---:|---|
{remaining_table}

优先补独立留出集与VLM有效端点，再分组处理OCR帧/重复字、网点图标召回、重叠汉字与手势端帽；训练需另立资源预算。失败输入、实际答案、oracle和下一步逐项保存在reports/REPAIR_FAILURES_20261211.json；排期见reports/OPTIMIZATION_BACKLOG_20261211.md。

## 复验

在H:/qinglong/syandaV8执行：

```powershell
& '.venv/Scripts/python.exe' -B tools/run_checks_bounded.py --log logs/repair_recheck/unit.log --timeout 90 -- -m unittest discover -s tests -v
& '.venv/Scripts/python.exe' -B tools/evaluate_capability.py --output-dir logs/repair_recheck/capability --memory-mb 1536 --timeout 240
& '.venv/Scripts/python.exe' -B tools/check_repair_input_equivalence.py --output-dir logs/repair_recheck/equivalence
```

原始logs/capability_20261211禁止覆盖；使用新目录。真实图片仅留本机，来源/哈希保存在tests/fixtures/capability_20261211。
'''
    (REPORTS / 'REPAIR_D20_1_20261211.md').write_text(text, encoding='utf-8')
    print(json.dumps({'baseline': summary['baseline'], 'final': summary['final'], 'gains': len(gains),
        'regressions': losses, 'equivalence_cases': len(parity), 'fixtures_checked': len(fixtures)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
