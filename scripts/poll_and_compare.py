"""Poll Kaggle kernels until terminal state, then pull outputs and run G3 compare.

Run:  /root/kv/bin/python scripts/poll_and_compare.py
Log:  kaggle/poll_and_compare.log
"""
import json
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
KAGGLE = WS / 'kaggle'
PY = '/root/kv/bin/python'
KAGGLE_CLI = '/root/kv/bin/kaggle'
LOG = KAGGLE / 'poll_and_compare.log'

KERNELS = {
    'planner-events': 'dilipbdilipb/gga-tb-planner-events',
    'gemma': 'dilipbdilipb/gga-tb-gemma',
    'drex-rec': 'dilipbdilipb/gga-tb-drex-rec',
}
TERMINAL = ('COMPLETE', 'ERROR', 'CANCEL')


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open('a', encoding='utf-8') as f:
        f.write(line + '\n')


def status(slug):
    r = subprocess.run([KAGGLE_CLI, 'kernels', 'status', slug],
                       capture_output=True, text=True)
    out = (r.stdout or r.stderr).strip()
    return out.splitlines()[-1] if out else 'UNKNOWN'


def pull(slug, dest):
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([KAGGLE_CLI, 'kernels', 'output', slug, '-p', str(dest)],
                       capture_output=True, text=True)
    log(f'pull {slug} -> {dest}: {(r.stdout or r.stderr).strip()[-200:]}')


def main():
    pending = dict(KERNELS)
    while pending:
        for name, slug in list(pending.items()):
            st = status(slug)
            log(f'{name}: {st}')
            if any(k in st for k in TERMINAL):
                pending.pop(name)
                if 'COMPLETE' in st:
                    dest = {'planner-events': 'out_planner_events_v5',
                            'gemma': 'tb-gemma_out',
                            'drex-rec': 'tb-drex-rec_out'}[name]
                    pull(slug, KAGGLE / dest)
        if pending:
            time.sleep(120)

    # G3 comparison once everything is pulled
    dirs = [KAGGLE / 'tb-drex-rec_out', KAGGLE / 'out_planner_events_v5']
    if (KAGGLE / 'tb-gemma_out' / 'agent_logs').exists() or list((KAGGLE / 'tb-gemma_out').rglob('agent_*.jsonl')):
        dirs.append(KAGGLE / 'tb-gemma_out')
    cmd = [PY, str(WS / 'scripts' / 'compare_runs.py')] + [str(d) for d in dirs]
    log('running: ' + ' '.join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=WS)
    out = r.stdout + '\n--- STDERR ---\n' + r.stderr
    (KAGGLE / 'G3_COMPARE.txt').write_text(out, encoding='utf-8')
    log('compare_runs done -> kaggle/G3_COMPARE.txt')


if __name__ == '__main__':
    main()
