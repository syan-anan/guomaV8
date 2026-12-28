"""Run one local Python check with the project's desktop resource budget."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from resource_limits import ProcessBudget

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--timeout', type=int, default=60)
    parser.add_argument('--memory-mb', type=int, default=1536)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('provide Python arguments after --')
    output = args.log.resolve()
    if not output.is_relative_to(ROOT / 'logs'):
        parser.error('log must stay within the project logs folder')
    output.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CPU_THREADS='1', INFER_WORKERS='1', PRELOAD_MODE='none',
        PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == 'nt' else 0
    budget = ProcessBudget(args.memory_mb)
    started, timed_out = time.monotonic(), False
    with output.open('w', encoding='utf-8') as log:
        child = subprocess.Popen([sys.executable, '-B', *command], cwd=ROOT, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        try:
            budget.assign(child)
            try:
                child.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
        finally:
            budget.close()
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=5)
    result = dict(exit_code=child.returncode, timeout=timed_out, process_stopped=child.poll() is not None,
        memory_limit_mb=args.memory_mb, cpu_affinity=1, priority='below-normal',
        peak_job_memory_bytes=budget.peak_bytes, elapsed_s=round(time.monotonic() - started, 2))
    output.with_suffix('.process.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(output.read_text(encoding='utf-8')[-14000:])
    print(json.dumps(result))
    return child.returncode if not timed_out else 124


if __name__ == '__main__':
    raise SystemExit(main())
