"""Check image transport parity with actual engines, serially and within a desktop budget."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from resource_limits import ProcessBudget

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / 'tests/fixtures/capability_20261211/cases.json'
GROUPS = {
    'clean-ocr': ['1001_synthetic_0', '1002_ocr_08', '1003_synthetic_3'],
    'idiom': ['1007_infer_phrase'],
    'overlap': ['1022_yidun_overlap'],
    'slide': ['1004_geetest_slide'],
    'prompt': ['1005_amort_1'],
    'icons': ['1006_geetest', '1006_bilibili'],
    'spatial': ['1008_gray_four'],
    'panel': ['1023_yidun_panel'],
    'curve': ['1024_tianai_curve', '1024_stroke_control'],
    'track': ['1025_avoid', '1025_gesture'],
    'arithmetic': ['1027_math_10'],
}


def worker(group, output):
    sys.path.insert(0, str(ROOT))
    from solver.runtime import configure_cpu
    configure_cpu()
    from api.server import SolveRequest, _build_params, _inference, _vlm_inference
    from solver.registry import solve
    from tools.evaluate_capability import judge
    cases = json.loads(CASES.read_text(encoding='utf-8'))['cases']
    results = []
    def resolve(value):
        if isinstance(value, dict) and set(value) == {'$file'}:
            return str(ROOT / value['$file'])
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        return value
    def encode(value, form):
        if isinstance(value, list):
            return [encode(item, form) for item in value]
        raw = Path(value).read_bytes()
        encoded = base64.b64encode(raw).decode('ascii')
        return {'path': value, 'bytes': raw, 'base64': encoded,
                'data-uri': 'data:image/png;base64,' + encoded}[form]
    try:
        for case_id in GROUPS[group]:
            case = next(row for row in cases if row['id'] == case_id)
            request = SolveRequest(type=case['type'], image=str(ROOT / case['image']),
                gap_image=str(ROOT / case['gap_image']) if case.get('gap_image') else None,
                extra=resolve(case['extra']))
            params = _build_params(case['type'], request)
            records = []
            for form in ('path', 'bytes', 'base64', 'data-uri'):
                values = dict(params)
                for key in ('img', 'bg', 'gap', 'aux', 'prompt_img', 'icons'):
                    if values.get(key) is not None and values.get(key) != []:
                        values[key] = encode(values[key], form)
                result = solve(case['type'], **values)
                verdict = judge(case, result)
                records.append({'form': form, 'code': result.get('code'), 'verdict': verdict,
                                'engine': result.get('data', {}).get('engine')})
            answers = [(record['code'], record['verdict']['status'],
                        {key: value for key, value in record['verdict'].get('measure', {}).items()
                         if key != 'track_end'}) for record in records]
            equal = all(answer == answers[0] for answer in answers[1:])
            results.append({'case_id': case_id, 'equivalent': equal, 'records': records})
            print(case_id, 'equivalent=' + str(equal), [row['verdict']['status'] for row in records], flush=True)
    finally:
        _inference.close()
        _vlm_inference.close()
    (output / (group + '.json')).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if all(row['equivalent'] for row in results) else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--worker', choices=GROUPS)
    parser.add_argument('--groups', help='comma separated groups; default runs every group')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT / 'logs'):
        parser.error('output-dir must stay within project logs')
    output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        return worker(args.worker, output)
    groups = args.groups.split(',') if args.groups else list(GROUPS)
    if any(group not in GROUPS for group in groups):
        parser.error('unknown group')
    env = dict(os.environ, CPU_THREADS='1', INFER_WORKERS='1', PRELOAD_MODE='none',
        PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 0
    processes, results = [], []
    for group in groups:
        budget = ProcessBudget(1536)
        started = time.monotonic()
        info = {'group': group, 'memory_limit_mb': 1536, 'cpu_affinity': 1, 'priority': 'below-normal'}
        with (output / (group + '.log')).open('w', encoding='utf-8') as log:
            child = subprocess.Popen([sys.executable, '-B', __file__, '--output-dir', str(output),
                '--worker', group], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            try:
                budget.assign(child)
                try:
                    child.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    info['timeout'] = True
            finally:
                budget.close()
                if child.poll() is None:
                    child.terminate()
                child.wait(timeout=5)
            info.update(exit_code=child.returncode, process_stopped=child.poll() is not None,
                peak_job_memory_bytes=budget.peak_bytes, elapsed_s=round(time.monotonic() - started, 2))
        processes.append(info)
        path = output / (group + '.json')
        if path.exists():
            results.extend(json.loads(path.read_text(encoding='utf-8')))
        print(json.dumps(info), flush=True)
    report = {'processes': processes, 'results': results}
    (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return 0 if len(results) == sum(len(GROUPS[group]) for group in groups) and all(
        row['equivalent'] for row in results) and all(row['exit_code'] == 0 for row in processes) else 1


if __name__ == '__main__':
    raise SystemExit(main())
