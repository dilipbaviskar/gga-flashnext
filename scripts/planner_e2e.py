"""P3-E1: local end-to-end planner scenarios with a fake backend (no GPU).

Runs gga.game.Game + gga_agent.Agent in one process (the drive_local.py pattern;
the official runner needs POSIX signals) against the testbed games. The policy is
a wait-only stub so the planner / recovery script are the only click sources.

Scenarios per game (tb_lanedef, tb_arena):
  correct - FakeBackend returns the right PLAY card; only the planner can start
  wrong   - FakeBackend returns a top-left card; asserts bad-coordinate handling
            and that MenuRecovery's sweep then starts the game
  off     - GGA_PLANNER=0 baseline, run twice to check determinism

    python scripts/planner_e2e.py                      # everything, prints a table
    python scripts/planner_e2e.py --scenario correct --game tb_lanedef --secs 20
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_TESTBED = _ROOT / 'testbed'
for p in (str(_TESTBED), str(_ROOT / 'src')):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault('GGA_ROOT', str(_TESTBED))
os.environ.setdefault('GGA_HEADLESS', '1')
os.environ.setdefault('GGA_AGENT_LOG', '1')

from gga.game import Game                     # noqa: E402
from gga.protocol import EpisodeEnded         # noqa: E402

from gga_agent import agent as agent_mod      # noqa: E402
from gga_agent import config                  # noqa: E402
from gga_agent import planner as planner_mod  # noqa: E402
from gga_agent.agent import Agent             # noqa: E402
from gga_agent.guard import frame_delta, frame_thumb  # noqa: E402

# PLAY button centres verified against testbed/assets/*/index.html canvas coords,
# converted to the planner's 0-999 grid (viewport fraction == canvas fraction).
GAMES = {
    'tb_lanedef': {'card': '{"mode":"menu","label":"PLAY","x":500,"y":611,"key":""}',
                   'why': 'PLAY rect 380-580 x 300-360 on 960x540 -> centre (0.50, 0.61)'},
    'tb_arena':   {'card': '{"mode":"menu","label":"PLAY","x":500,"y":528,"key":""}',
                   'why': 'PLAY rect 400-600 x 300-360 on 1000x625 -> centre (0.50, 0.53)'},
}
WRONG_CARD = '{"mode":"menu","label":"PLAY","x":20,"y":20,"key":""}'   # top-left corner
WRONG_GRID = (20 / 999.0, 20 / 999.0)

OUT_ROOT = _ROOT / 'experiments' / 'planner_e2e'


class WaitPolicy:
    """Never clicks: every decision is `wait`, so only the planner or the
    recovery script can move the screen."""
    name = 'wait-only'

    def new_game(self, options, info):
        pass

    def choose(self, obs, options, ctx):
        return 'wait', 1.0


def _read_events(log_dir: Path):
    events = []
    for path in sorted(log_dir.glob('agent_*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    return events


def run_episode(game_name, card, planner_on, secs, log_dir, recovery=False):
    """One in-process episode. Returns (records, summary dict)."""
    config.PLANNER = planner_on
    config.PLANNER_SYNC = True
    config.PLANNER_MODE = 'events'
    config.OPENER = False
    config.RECOVERY = recovery
    config.CLICK_FLOOR = 24 if recovery else config.CLICK_FLOOR
    config.LOG_DIR = str(log_dir)
    config.LOG = True
    agent_mod.make_policy = lambda kind: WaitPolicy()

    backend = planner_mod.FakeBackend(card)
    planner_mod.backend_from_main = lambda: ('fake', backend)

    game = Game(game_name)
    game.initialize({'minutes': secs / 60.0})
    tools = game.tools()
    agent = Agent()

    records = []
    prev_thumb = None
    deltas = []
    try:
        while not game.is_terminal():
            try:
                obs = game.get_observation()
            except EpisodeEnded:
                break
            if obs.info.get('remaining_s') == 0.0 or obs.elapsed_s >= secs:
                break
            thumb = frame_thumb(obs.image)
            delta = frame_delta(prev_thumb, thumb) if prev_thumb is not None else None
            prev_thumb = thumb
            deltas.append(delta)
            action = agent.step(obs, tools)
            records.append({
                't': round(obs.elapsed_s, 2),
                'tool': action.tool,
                'params': {k: v for k, v in action.params.items()
                           if k in ('x', 'y', 'key', 'duration_ms')},
                'choice': action.meta.get('choice'),
                'source': agent._last_source,
                'delta': None if delta is None else round(delta, 3),
            })
            result = game.handle_tool(action.tool, action.params, None)
            records[-1]['ok'] = bool(result.get('ok'))
    finally:
        game.stop()

    # first turn where the screen changed substantially (and stayed changed)
    clear_t = None
    for i, d in enumerate(deltas):
        if d is not None and d > config.STUCK_THRESHOLD:
            clear_t = records[i]['t'] if i < len(records) else None
            break
    events = _read_events(log_dir)
    kinds = [e.get('event') for e in events]
    planner_events = [e for e in events if e.get('event') == 'planner']
    summary = {
        'game': game_name,
        'planner_on': planner_on,
        'recovery': recovery,
        'secs': secs,
        'turns': len(records),
        'clear_t': clear_t,
        'planner_clicks': sum(1 for r in records
                              if r['source'] == 'planner' and r['tool'] == 'click'),
        'planner_keys': sum(1 for r in records
                            if r['source'] == 'planner' and r['tool'] == 'press_key'),
        'script_turns': sum(1 for r in records if r['source'] == 'script'),
        'guard_turns': sum(1 for r in records if r['source'] == 'guard'),
        'model_turns': sum(1 for r in records if r['source'] == 'model'),
        'planner_init_ok': any(e.get('event') == 'planner_init' and e.get('ok')
                               for e in events),
        'planner_requests': len(planner_events),
        'planner_request_reasons': sorted({e.get('reason') for e in planner_events
                                           if e.get('reason')}),
        'planner_bad': [list(b) for b in getattr(agent.planner, 'bad', [])]
                       if agent.planner is not None else [],
        'menu_mem': len(getattr(agent, '_menu_mem', []) or []),
        'verified': getattr(agent, '_planner_verified', 0),
        'events': sorted(set(kinds)),
        'recovery_summary': [e for e in events
                             if e.get('event') in ('recovery_summary',
                                                   'escalation_summary')],
        'score': game.get_score() if hasattr(game, 'get_score') else None,
    }
    return records, summary, backend


def scenario_correct(game_name, secs):
    log_dir = OUT_ROOT / f'correct_{game_name}'
    card = GAMES[game_name]['card']
    records, summary, backend = run_episode(game_name, card, True, secs, log_dir)
    # did a planner click immediately precede the big screen change?
    click_t = next((r['t'] for r in records
                    if r['source'] == 'planner' and r['tool'] == 'click'), None)
    summary['first_planner_click_t'] = click_t
    summary['card'] = card
    summary['expect'] = GAMES[game_name]['why']
    summary['scenario'] = 'correct'
    ok = (summary['planner_init_ok'] and summary['planner_clicks'] >= 1
          and summary['clear_t'] is not None
          and click_t is not None and summary['clear_t'] <= click_t + 2.0)
    summary['verdict'] = 'PASS' if ok else 'FAIL'
    return summary, records


def scenario_wrong(game_name, secs):
    log_dir = OUT_ROOT / f'wrong_{game_name}'
    records, summary, backend = run_episode(game_name, WRONG_CARD, True, secs,
                                            log_dir, recovery=True)
    # the wrong coordinate must be marked bad and never clicked twice
    wrong_clicks = [r for r in records
                    if r['source'] == 'planner' and r['tool'] == 'click'
                    and abs(r['params'].get('x', -1) / 1599.0 - WRONG_GRID[0]) < 0.01
                    and abs(r['params'].get('y', -1) / 899.0 - WRONG_GRID[1]) < 0.01]
    summary['wrong_clicks'] = len(wrong_clicks)
    summary['wrong_click_t'] = wrong_clicks[0]['t'] if wrong_clicks else None
    summary['card'] = WRONG_CARD
    summary['scenario'] = 'wrong'
    ok = (summary['planner_clicks'] >= 1
          and len(summary['planner_bad']) >= 1
          and summary['wrong_clicks'] == 1
          and summary['clear_t'] is not None)
    summary['verdict'] = 'PASS' if ok else 'FAIL'
    return summary, records


def scenario_off(game_name, secs):
    """GGA_PLANNER=0, run twice: identical choice streams = flag-off determinism."""
    outs = []
    for rep in (1, 2):
        log_dir = OUT_ROOT / f'off{rep}_{game_name}'
        records, summary, _ = run_episode(game_name, WRONG_CARD, False, secs, log_dir)
        summary['rep'] = rep
        summary['scenario'] = 'off'
        summary['planner_events'] = summary['planner_requests']
        summary['choices'] = [r['choice'] for r in records]
        summary['verdict'] = ('PASS' if summary['planner_requests'] == 0
                              and not summary['planner_init_ok'] else 'FAIL')
        outs.append((summary, records))
    identical = outs[0][1] and outs[1][1] and \
        [r['choice'] for r in outs[0][1]] == [r['choice'] for r in outs[1][1]] \
        and [r['tool'] for r in outs[0][1]] == [r['tool'] for r in outs[1][1]]
    for s, _ in outs:
        s['identical_to_rep1'] = identical
    return outs


def main():
    global OUT_ROOT
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', choices=['correct', 'wrong', 'off', 'all'],
                    default='all')
    ap.add_argument('--game', choices=sorted(GAMES), default=None)
    ap.add_argument('--secs', type=float, default=20.0)
    ap.add_argument('--out', default=str(OUT_ROOT))
    a = ap.parse_args()

    OUT_ROOT = Path(a.out)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    games = [a.game] if a.game else sorted(GAMES)
    scenarios = (['correct', 'wrong', 'off'] if a.scenario == 'all'
                 else [a.scenario])
    results = []
    for game_name in games:
        for sc in scenarios:
            print(f'=== {sc} / {game_name} ({a.secs}s) ===', flush=True)
            t0 = time.time()
            if sc == 'correct':
                summary, records = scenario_correct(game_name, a.secs)
                results.append(summary)
            elif sc == 'wrong':
                summary, records = scenario_wrong(game_name, a.secs)
                results.append(summary)
            else:
                for summary, _ in scenario_off(game_name, a.secs):
                    results.append(summary)
            print(f'    wall={time.time() - t0:.1f}s', flush=True)

    print('\n=== summary ===')
    for s in results:
        line = {k: s.get(k) for k in (
            'scenario', 'game', 'rep', 'turns', 'clear_t', 'planner_clicks',
            'script_turns', 'guard_turns', 'model_turns', 'wrong_clicks',
            'planner_bad', 'verified', 'planner_requests',
            'planner_request_reasons', 'identical_to_rep1', 'score',
            'verdict') if k in s or k == 'rep'}
        line['scenario'] = s.get('scenario') or \
            ('off' if s.get('planner_on') is False else '?')
        print(json.dumps(line, default=str))

    (OUT_ROOT / 'planner_e2e_results.json').write_text(
        json.dumps(results, indent=1, default=str))
    fails = [s for s in results if s.get('verdict') != 'PASS']
    print(f'\n{len(results) - len(fails)}/{len(results)} scenario runs PASS')
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
