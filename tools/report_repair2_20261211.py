"""Summarize repair two while retaining every frozen input and prior report."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'logs/repair2_20261211'
REPORTS = ROOT / 'reports'


def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts(rows):
    return dict(Counter(row['status'] for row in rows))


def main():
    runs = [read(path) for path in ('logs/capability_20261211/results.json',
        'logs/repair_20261211/final/results.json', 'logs/repair2_20261211/final2/results.json')]
    versions = [{r['case']['id']: r for r in run['results']} for run in runs]
    old, first, new = versions
    final = runs[2]
    assert len(old) == len(first) == len(new) == 95
    assert set(old) == set(first) == set(new)
    assert all(new[k]['case'] == first[k]['case'] == old[k]['case'] for k in new)
    assert len({run['manifest_sha256'] for run in runs}) == 1
    assert len(final['processes']) == 26
    assert all(p['exit_code'] == 0 and p['process_stopped'] for p in final['processes'])
    frozen = [{'path': r['Path'], 'unchanged': sha(r['Path']) == r['Hash'].lower()}
        for r in read('logs/repair_20261211/frozen_baseline_sha256.json')]
    fixtures = read('tests/fixtures/capability_20261211/SHA256SUMS.json')
    fixture_errors = [p for p, expected in fixtures.items() if sha(ROOT/p) != expected]
    assert all(r['unchanged'] for r in frozen) and not fixture_errors
    gains = [k for k in new if new[k]['status'] == 'passed' and first[k]['status'] != 'passed']
    losses = [k for k in new if new[k]['status'] != 'passed' and first[k]['status'] == 'passed']
    assert not losses
    domains = {'public-real', 'synthetic', 'public-synthetic-train-split'}
    mains = [counts(r for r in version.values() if r['case']['domain'] in domains) for version in versions]
    per_type = []
    for code in sorted({r['case']['type'] for r in new.values()}):
        entries = [counts(r for r in version.values() if r['case']['type'] == code) for version in versions]
        per_type.append(dict(type=code,total=sum(entries[2].values()),
            original=entries[0],previous=entries[1],final=entries[2]))
    parity = read('logs/repair2_20261211/equivalence/results.json')
    assert len(parity['results']) == 16
    assert all(r['equivalent'] and all(v['verdict']['status']=='passed' for v in r['records'])
               for r in parity['results'])
    assert all(p['exit_code']==0 and p['process_stopped'] for p in parity['processes'])
    controls = read('logs/repair2_20261211/controls_summary.json')
    controls['icons'] = read('logs/repair2_20261211/icon_controls.json')
    controls['rotation_batch_equivalence'] = read('logs/repair2_20261211/rotation_batch_equivalence.json')
    assert controls['rotation_batch_equivalence']['passed']
    unit = read('logs/repair2_20261211/unit_final2.process.json')
    assert unit['exit_code']==0 and unit['process_stopped']
    unit_log = (RUN/'unit_final2.log').read_bytes().replace(b'\0',b'').decode('utf-8',errors='replace')
    assert 'Ran 71 tests' in unit_log and '\nOK' in unit_log
    residuals = []
    for key,row in new.items():
        if row['status']=='passed':
            continue
        if key=='1011_no_gap_boundary':
            reason='缺少gap，两个无gap检测器都没有有效检测；保留-101，数值oracle仍未匹配。'
            action='提供拼图图像或原点；仅有背景无法可靠确定移动距离。'
        elif row['status']=='dependency-blocked':
            reason='默认模型图像探针HTTP404 cc_switch_upstream_error；目录模型gpt-6.1-sol图像探针HTTP403 client_not_allowed。'
            action='当前客户端取得可调用的图像模型与端点后，复验四个语义入口；未绕过403或更改代理。'
        else:
            raise AssertionError('unmapped residual '+key)
        residuals.append(dict(case_id=key,type=row['case']['type'],status=row['status'],cause=reason,
            next_step=action,input=row['case'],actual=row.get('body'),measure=row.get('measure'),
            evidence='logs/repair2_20261211/final2/results.json#'+key))
    independent = []
    for row in read('logs/repair2_20261211/ocr_controls.json')['cases']:
        if row['after']!=row['truth']:
            independent.append(dict(kind='OCR independent control',record=row,
                next_step='补触字分割、大小写证据与独立字体域；控制集不能当线上准确率。'))
    for row in controls['overlap']:
        if row['overlay'] and not row['matched']:
            independent.append(dict(kind='overlap independent control',record=row,
                next_step='扩候选召回和遮挡域，当前拒绝未计入通过。'))
    independent.append(dict(kind='duplicate character order',total=6,ordered_passed=5,
        visually_equivalent_passed=6,next_step='百发百中两个百按左到右，与随机插入顺序不同；保留原始失败。'))
    gesture = new['1025_gesture']['measure']
    rotation = new['1009_baidu']
    independent.append(dict(kind='rotation cold-start latency and angle margin',
        elapsed_ms=rotation['elapsed_ms'],measure=rotation['measure'],
        earlier_timeout='logs/repair2_20261211/final2/before_followup/type_1009.jsonl',
        batch4_timeout='logs/repair2_20261211/rotation_api_batch4.jsonl',
        next_step='维持原55秒期限；当前51.76秒余量小，角度65.5对60±6也近边界，需独立旋转图及实际负载复验。'))
    independent.append(dict(kind='gesture tolerance margin',measure=gesture,
        next_step='14.996px接近15px，需扩独立细管、弯曲、端帽图后继续改进。'))
    names = ('solver/clean_ocr.py','solver/idiom.py','solver/ocr.py','solver/logic_v2.py',
        'solver/registry.py','solver/click.py','solver/engines/_1025_track.py',
        'solver/engines/_text_overlap.py','solver/engines/_icon_color_shape.py','solver/engines/_1009_clip.py',
        'tests/test_repair2.py','tools/check_repair_input_equivalence.py',
        'models.manifest.json','vendor/idioms/words.txt','vendor/idioms/frequency.json')
    summary = dict(date='2026-12-11',version=final['version'],manifest_sha256=final['manifest_sha256'],
        original=counts(old.values()),previous=counts(first.values()),final=counts(new.values()),
        main_original=mains[0],main_previous=mains[1],main_final=mains[2],gained_ids=gains,
        regressed_ids=losses,per_type=per_type,controls=controls,equivalence_cases=parity['results'],
        equivalence_processes=parity['processes'],unit_tests_passed=71,unit_process=unit,
        frozen_checks=frozen,fixture_files_verified=len(fixtures),fixture_errors=fixture_errors,
        peak_job_memory_bytes=max(p['peak_job_memory_bytes'] for p in final['processes']),
        summed_type_elapsed_s=round(sum(p['elapsed_s'] for p in final['processes']),2),
        source_sha256={p:sha(ROOT/p) for p in names},remaining_frozen=residuals,
        remaining_independent=independent)
    (RUN/'repair_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (REPORTS/'REPAIR2_FAILURES_20261211.json').write_text(json.dumps(dict(frozen=residuals,
        independent=independent),ensure_ascii=False,indent=2),encoding='utf-8')
    table=['| 类型 | 原始 | 第一轮 | 第二轮 | 阻断 |','|---|---:|---:|---:|---:|']
    for row in per_type:
        table.append(f"| {row['type']} | {row['original'].get('passed',0)}/{row['total']} | "
            f"{row['previous'].get('passed',0)}/{row['total']} | {row['final'].get('passed',0)}/{row['total']} | "
            f"{row['final'].get('dependency-blocked',0)} |")
    text=f'''# D20.1 第二轮修复验收 · 2026-12-11

冻结95项由原始39项、第一轮71项提升到第二轮{summary['final'].get('passed',0)}项匹配；本轮新增{len(gains)}项，第一轮已通过项回退{len(losses)}项。剩1项缺gap数值未求出、4项视觉服务阻断。主检查78项为74匹配、4阻断。当前不能称为全部完美。

## 范围与口径

同一26类、95项、50个不同主图，包含别名/编码复用、合成OCR、公开真实图及公开train split。经过真实FastAPI /solve的ASGI参数、推理池与响应；未向验证码厂商提交。111个fixture及3份冻结哈希均未变，没有改答案、删失败或放宽容差。主检查外的positions传入、pass-through与缺输入边界不能代表视觉能力。

## 修复

- OCR：仅干净浅底单行激活；原灰度/保持基线的字符重排分别读default和beta，以内容共识和大小写证据仲裁；保留i/j点部件，区分字高与下伸笔画。1001/1002/1003冻结23/23。证据不足保留原答案。
- 图标：单色提示轮廓对完整彩色区域做旋转/尺度相关匹配；候选去重、全局一对一分配、margin拒绝；旧引擎按提示index输出。B站同图七条别名/编码检查修复，不能当七张独立图片。
- 语序：通用29502条成语词典，真实OCR与字形嵌入证据；频率只在可见字符多重集相同且优势足够时裁定。重复字按左到右，证据不足明确拒绝。
- 重叠字：LAB分层、亮白遮挡可见笔画匹配、真实OCR佐证、唯一分配与暴露粗笔画落点。冻结1022为6/6；三点误差10.82/9.22/9.06px，阈值12px。无效小区域拒绝，图像/文件异常回退，超时继续抛出。
- 手势：限定宽U形亮管，按列上下边界平滑、形态内缩、长轮廓恢复路径。端点{gesture['endpoint_error']:.3f}px，路径Hausdorff {gesture['path_hausdorff_px']:.3f}px，阈值15px；余量极小。
- 旋转：最终复验曾冷启动超过55秒API期限，原始超时保留于final2/before_followup。批4探针47.6秒但API仍超时，该失败也保留。最终改为每批8张同时流过两个塔，不预存全部角度的两套输入张量；所有角度和模型不变，真实API仍65.5°、{rotation['elapsed_ms']/1000:.2f}秒，峰值{next(p['peak_job_memory_bytes'] for p in final['processes'] if p['type']==1009)/1048576:.1f}MiB。未放宽55秒期限；时间与角度余量仍小，单次通过不证明永不超时，参考角度60±6°仍待人工复核。
- 运行数据：词典和频率纳入models.manifest.json就绪检查，MIT许可证及来源哈希随vendor/idioms保留。

## 类型结果

{chr(10).join(table)}

## 独立控制与仍有的问题

- 24张随机字体控制：原4/24正确，现{controls['ocr']['after_exact']}/24，新增{controls['ocr']['gains']}，此前正确回退{controls['ocr']['regressions']}；彩色、多行、纹理3个负例拒绝激活。其余6张仍错。这些已使用过的控制不能再当未来盲测集。
- 六组成语：词组6/6正确；严格生成插入顺序5/6。百发百中两个百交换造成原序不匹配；允许同字互换的单独分析6/6，原失败保留。
- 三组宽度24/32/40的独立U管几何控制误差小于6px，实际实现单元检查通过。真实手势只验一张已还原图，没有验证乱序还原或线上提交。
- 两张独立白笔画遮挡字图被新分支拒绝；无覆盖图和空图也拒绝。冻结重叠字的一张成功不代表通用能力。
- 独立三形状图标的顺序和坐标匹配，最大误差1.42px；空图拒绝。另有顺序、一对一和模糊拒绝单元检查。
- 旋转batch2与batch8在11个独立角度（含尾批3张）的归一化特征数值一致：CLIP最大绝对差2.39e-7，DINO为0，阈值atol2e-6/rtol1e-4；真实API角度仍65.5°。
- 缺gap：两个现有检测器都method=none/confidence=0；缺拼图原点不能可靠推出位移。保留-101且数值oracle计未匹配，不能把拒绝算答案通过。
- 视觉服务：/models返回gpt-6.1-sol且标记图像输入；红圆图像探针默认别名HTTP404 cc_switch_upstream_error，目录模型HTTP403 client_not_allowed。四条语义入口仍阻断，未改变全局代理、凭据、模型路由或绕过403。

## 验证与资源

71项unittest通过。16个实际场景、64次推理，在路径、bytes、裸Base64、Data URI下oracle均匹配且投影一致；随机轨迹比较距离与有效性。完整26个评测子进程均exit0并退出，累计{summary['summed_type_elapsed_s']}秒；全量峰值{summary['peak_job_memory_bytes']:,}bytes（{summary['peak_job_memory_bytes']/1048576:.1f}MiB）。串行、单逻辑CPU、below-normal、1536MiB Job预算，禁GPU。

本轮验证平台为Windows，未执行Linux容器与字体域复验。未安装、训练、下载模型、构建Docker、部署、发布或启动监听服务/常驻watcher。保留既有变更，修改前副本在logs/repair2_20261211/before。就绪/哈希/diff/进程最终检查见logs/repair2_20261211/final_checks.json。

## 数据来源

vendor/idioms/SOURCE.json记录pwxcoo/chinese-xinhua，29502词；SOURCE.jieba.json记录fxsjy/jieba，28289频率条目。均MIT。ref为master，immutable_commit=null，没有把分支当固定提交。文件SHA256在来源JSON及models.manifest.json；无图片答案、坐标或按答案特设词单。

## 复验

在H:/qinglong/syandaV8执行，使用新的日志目录：

~~~powershell
& '.venv/Scripts/python.exe' -B tools/run_checks_bounded.py --log logs/repair2_recheck/unit.log --timeout 120 -- -m unittest discover -s tests -v
& '.venv/Scripts/python.exe' -B tools/evaluate_capability.py --output-dir logs/repair2_recheck/full --memory-mb 1536 --timeout 180
& '.venv/Scripts/python.exe' -B tools/check_repair_input_equivalence.py --output-dir logs/repair2_recheck/equivalence
~~~

完整比较：logs/repair2_20261211/repair_summary.json。五条冻结残余、六张独立OCR、两张重叠字拒绝、重复字顺序及手势余量单列于REPAIR2_FAILURES_20261211.json。第一轮报告和原始评测保持独立。
'''
    (REPORTS/'REPAIR2_D20_1_20261211.md').write_text(text,encoding='utf-8')
    print(json.dumps(dict(final=summary['final'],gains=len(gains),regressions=len(losses),
        main_final=summary['main_final'],fixture_files=len(fixtures)),ensure_ascii=False))


if __name__=='__main__':
    main()
