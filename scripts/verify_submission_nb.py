"""Verify a built submission notebook cannot fail for avoidable reasons.

Usage:
    python scripts/verify_submission_nb.py <notebook.ipynb> <kernel-metadata.json> [--finder]

Prints PASS/FAIL for each check and exits non-zero on any failure. Does not push or submit.
"""
import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'

DREX_MODEL = 'nace-ai/drex-max/Transformers/v1/1'
QWEN_MODEL = 'qwen-lm/qwen-3-vl/transformers/8b-instruct/1'
COMPETITION = 'generalist-gaming-agent'
EXPECTED_MACHINE_SHAPE = 'NvidiaRtxPro6000'

SERVE_MARKER = 'GGAInferenceServer().run()'
DEMO_MARKER = 'Game(name'
PLANNER_BLOCK_MARKER = 'planner_status = {'
PACKAGE_MARKER = '/kaggle/working/gga_pkg'
AGENT_PY_MARKER = '/kaggle/working/agent.py'

FORBIDDEN_ENV = ('GGA_LATENCY_PROF', 'GGA_STEP_PROF', 'GGA_PLANNER_SYNC')
FORBIDDEN_SUBSTRINGS = ('--demo-video',)

_ENV_SET = re.compile(
    r"""os\.environ\[\s*(["'])(?P<key>[^"']+)\1\s*\]\s*=\s*(?P<val>.+)"""
)
_ENV_SETDEFAULT = re.compile(
    r"""os\.environ\.setdefault\(\s*(["'])(?P<key>[^"']+)\1\s*,\s*(["'])(?P<val>[^"']*)\3"""
)


def _cell_source(cell: dict) -> str:
    source = cell.get('source', '')
    return ''.join(source) if isinstance(source, list) else str(source)


def _code_cells(notebook: dict) -> list[dict]:
    return [c for c in notebook.get('cells', []) if c.get('cell_type') == 'code']


def _sources(notebook: dict) -> list[str]:
    return [_cell_source(c) for c in _code_cells(notebook)]


def _env_lines(sources: list[str]) -> list[str]:
    lines = []
    for src in sources:
        for line in src.splitlines():
            if 'os.environ' in line:
                lines.append(line.strip())
    return lines


def _env_assignments(sources: list[str]) -> dict[str, str]:
    env = {}
    for src in sources:
        for line in src.splitlines():
            m = _ENV_SET.search(line)
            if m:
                env[m.group('key')] = m.group('val').strip()
                continue
            m = _ENV_SETDEFAULT.search(line)
            if m:
                env[m.group('key')] = m.group('val')
    return env


def _unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _embedded_files(package_source: str):
    for line in package_source.splitlines():
        if line.startswith('FILES = '):
            literal = line[len('FILES = '):].strip()
            try:
                data = ast.literal_eval(literal)
            except Exception:
                return None
            return data if isinstance(data, dict) else None
    return None


def _local_package_files() -> dict[str, str]:
    files = {}
    for path in sorted(SRC.rglob('*.py')):
        rel = path.relative_to(SRC).as_posix()
        files[rel] = path.read_text(encoding='utf-8')
    return files


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def check_submission(notebook_path: Path, metadata_path: Path, finder: bool = False):
    notebook = json.loads(Path(notebook_path).read_text(encoding='utf-8'))
    metadata = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    code = _code_cells(notebook)
    sources = _sources(notebook)
    all_source = '\n'.join(sources)
    env = _env_assignments(sources)
    env_lines = _env_lines(sources)

    checks = []

    def add(name, ok, detail=''):
        checks.append((name, bool(ok), detail))

    add('no_demo_cell', not any(DEMO_MARKER in s for s in sources),
        'no Game(name demo cell' if not any(DEMO_MARKER in s for s in sources)
        else 'demo cell present')

    serve_ok = bool(code) and SERVE_MARKER in _cell_source(code[-1])
    add('serve_cell_last', serve_ok,
        'last code cell runs GGAInferenceServer' if serve_ok else 'serve cell missing or not last')

    if finder:
        add('planner_block_once', True, 'skipped for finder branch')
        add('required_env', _unquote(env.get('GGA_MENU_FINDER', '')) == '1',
            f"GGA_MENU_FINDER={env.get('GGA_MENU_FINDER')}")
    else:
        count = all_source.count(PLANNER_BLOCK_MARKER)
        add('planner_block_once', count == 1,
            f'{count} planner block(s)' if count != 1 else 'planner block present once')
        add('required_env', _unquote(env.get('GGA_PLANNER', '')) == '1',
            f"GGA_PLANNER={env.get('GGA_PLANNER')}")

    compile_ok = True
    compile_err = ''
    for i, cell in enumerate(code):
        src = _cell_source(cell)
        try:
            compile(src, f'cell-{i}', 'exec')
        except SyntaxError as exc:
            compile_ok = False
            compile_err = f'cell {i}: {exc}'
            break
    add('cells_compile', compile_ok, compile_err or f'{len(code)} code cells compile')
    add('env_lines', True, f'{len(env_lines)} env line(s)')

    model_sources = metadata.get('model_sources') or []
    if finder:
        models_ok = DREX_MODEL in model_sources
        detail = f'model_sources={model_sources}'
    else:
        models_ok = DREX_MODEL in model_sources and QWEN_MODEL in model_sources
        detail = f'model_sources={model_sources}'
    add('model_sources', models_ok, detail)

    competitions = metadata.get('competition_sources') or []
    add('competition_source', COMPETITION in competitions,
        f'competition_sources={competitions}')
    add('internet_disabled', metadata.get('enable_internet') is False,
        f"enable_internet={metadata.get('enable_internet')}")
    add('gpu_machine_shape',
        metadata.get('enable_gpu') is True
        and metadata.get('machine_shape') == EXPECTED_MACHINE_SHAPE,
        f"enable_gpu={metadata.get('enable_gpu')} machine_shape={metadata.get('machine_shape')}")

    forbidden_env = [k for k in FORBIDDEN_ENV if k in env]
    forbidden_sub = [s for s in FORBIDDEN_SUBSTRINGS if s in all_source]
    add('no_test_flags', not forbidden_env and not forbidden_sub,
        f'forbidden env={forbidden_env} substrings={forbidden_sub}'
        if forbidden_env or forbidden_sub else 'no test/debug flags')

    package_cells = [s for s in sources if PACKAGE_MARKER in s and 'FILES = ' in s]
    package_src = package_cells[0] if package_cells else ''
    writes_agent = AGENT_PY_MARKER in package_src and 'write_text' in package_src
    add('package_writes_agent', writes_agent,
        'package cell writes /kaggle/working/agent.py' if writes_agent else 'agent.py write missing')

    embedded = _embedded_files(package_src) if package_src else None
    if embedded is None:
        add('package_hash_match', False, 'FILES dict not found in package cell')
    else:
        local = _local_package_files()
        mismatches = []
        if set(embedded) != set(local):
            only_nb = sorted(set(embedded) - set(local))[:3]
            only_src = sorted(set(local) - set(embedded))[:3]
            mismatches.append(f'key mismatch nb-only={only_nb} src-only={only_src}')
        else:
            for rel in sorted(local):
                if _sha(embedded[rel]) != _sha(local[rel]):
                    mismatches.append(rel)
                    if len(mismatches) >= 3:
                        break
        add('package_hash_match', not mismatches,
            'embedded package matches src/gga_agent' if not mismatches
            else f'mismatch: {mismatches}')

    return checks, env_lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebook', type=Path)
    parser.add_argument('metadata', type=Path)
    parser.add_argument('--finder', action='store_true',
                        help='branch-c heuristic finder submission (no planner block)')
    args = parser.parse_args(argv)

    checks, env_lines = check_submission(args.notebook, args.metadata, finder=args.finder)

    print('ENV LINES')
    for line in env_lines:
        print(f'  {line}')
    print()

    failures = 0
    for name, ok, detail in checks:
        print(f'{"PASS" if ok else "FAIL"} {name}' + (f' - {detail}' if detail else ''))
        failures += 0 if ok else 1
    print(f'\n{len(checks) - failures}/{len(checks)} checks passed')
    return 0 if failures == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
