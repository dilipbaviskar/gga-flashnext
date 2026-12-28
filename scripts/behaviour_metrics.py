"""Per-game behaviour metrics from decision logs (steps.jsonl records or the agent's
agent_*.jsonl telemetry — both carry enough fields; steps.jsonl is the common source).

Replaces the old "idle%" (reconstructed held-key time, ~100% by construction on click
games) with measures of *what the agent actually does*:

- decisions_per_min    step records per minute of episode time
- distinct_options     distinct meta.choice values (falls back to tool name)
- top_option_share     fraction of decisions using the single most common option
- longest_streak       longest run of the same option in a row
- alternation          fraction of length-3 windows that go A,B,A (choice[i]==choice[i+2]
                       and choice[i]!=choice[i+1]); ~1.0 means a two-option loop
- stuck_per_min        'recover ...' choices per minute (stuck-detector recoveries)
- refused              count of records with ok=False
- click_effect_pct     of click decisions, % after which the observation image hash
                       changed ~1 s later (did the click visibly do anything?)
- approx_idle_pct      kept for reference only: the old held-key estimate

loop_flag(): alternation > 0.8 or top_option_share > 0.9 over >= 40 decisions -> LOOP?
"""
import json
import os
import statistics
from collections import Counter, deque


def _elapsed(rec):
    return rec.get('elapsed_s', rec.get('t'))


def _choice(rec):
    meta = rec.get('meta') or {}
    c = meta.get('choice') or rec.get('choice')   # steps.jsonl meta vs agent_*.jsonl top level
    if c:
        return c
    tool = rec.get('tool')
    return tool if tool else '?'


def load_steps(path):
    out = []
    try:
        for line in open(path, encoding='utf-8', errors='replace'):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    return out


def behaviour_metrics(steps):
    """steps: parsed steps.jsonl records (oldest first). Returns a dict; values are
    None when the log is too short to say anything."""
    timed = [s for s in steps if _elapsed(s) is not None]
    n = len(timed)
    if n == 0:
        return {'decisions': 0}
    times = [_elapsed(s) for s in timed]
    span_s = times[-1] - times[0]
    minutes = span_s / 60.0 if span_s > 1 else (n / 20.0 / 60.0)   # ~20 steps/s fallback
    minutes = max(minutes, 1e-6)

    choices = [_choice(s) for s in timed]
    counts = {}
    for c in choices:
        counts[c] = counts.get(c, 0) + 1
    top = max(counts.values()) if counts else 0
    top_name = max(counts, key=counts.get) if counts else ''

    streak = best = 0
    prev = None
    for c in choices:
        streak = streak + 1 if c == prev else 1
        best = max(best, streak)
        prev = c

    alt = sum(1 for i in range(n - 2)
              if choices[i] == choices[i + 2] and choices[i] != choices[i + 1])
    alternation = alt / max(n - 2, 1)

    recoveries = sum(1 for c in choices if c.startswith('recover'))
    refused = sum(1 for s in timed if s.get('ok') is False)

    # did a click do anything? compare the obs hash ~1 s later (first step at/after +1 s)
    changed = seen_clicks = 0
    for i, s in enumerate(timed):
        if s.get('tool') != 'click':
            continue
        j = next((k for k in range(i + 1, n) if times[k] >= times[i] + 1.0), None)
        if j is None:
            continue
        h0, h1 = s.get('obs_image_sha256'), timed[j].get('obs_image_sha256')
        if h0 and h1:
            seen_clicks += 1
            changed += h0 != h1
    click_effect = 100.0 * changed / seen_clicks if seen_clicks else None

    return {
        'decisions': n,
        'minutes': round(span_s / 60.0, 2),
        'decisions_per_min': round(n / minutes, 1),
        'distinct_options': len(counts),
        'top_option': top_name,
        'top_option_share': round(top / n, 3),
        'top3': [(c, round(v / n, 3)) for c, v in Counter(choices).most_common(3)],
        'wait_share': round(sum(1 for c in choices if c == 'wait') / n, 3),
        'stuck_count': recoveries,
        'longest_streak': best,
        'alternation': round(alternation, 3),
        'stuck_per_min': round(recoveries / minutes, 2),
        'refused': refused,
        'click_effect_pct': round(click_effect, 1) if click_effect is not None else None,
    }


def loop_flag(m):
    """True when the behaviour metrics look like a degenerate loop."""
    n = m.get('decisions', 0)
    return n >= 40 and (m.get('alternation', 0) > 0.8 or m.get('top_option_share', 0) > 0.9)


# ---------------------------------------------------------------- Phase 2.5 extended metrics

def _lat(rec):
    return rec.get('latency', rec.get('reply_s'))


def _opt_counts(records):
    counts = {}
    for r in records:
        if r.get('event') == 'options':
            for k, v in (r.get('counts') or {}).items():
                counts[k] = counts.get(k, 0) + v
            return counts
    return counts


def extended_metrics(records):
    """Full per-game metric set from agent_*.jsonl records (decision rows plus
    event='guard'/'options' rows). Missing fields stay None — never inferred."""
    decisions = [r for r in records
                 if r.get('event') not in ('warmup', 'new_game', 'guard', 'options')
                 and _choice(r) not in (None, '?')]
    n = len(decisions)
    out = {'decisions': n}
    if n == 0:
        return out
    times = [_elapsed(r) for r in decisions if _elapsed(r) is not None]
    span = (times[-1] - times[0]) if len(times) > 1 else 0.0
    minutes = max(span / 60.0, 1e-6)
    choices = [_choice(r) for r in decisions]
    counts = Counter(choices)
    top3 = counts.most_common(3)
    streak = best = 0
    prev = None
    for c in choices:
        streak = streak + 1 if c == prev else 1
        best = max(best, streak)
        prev = c
    alt = sum(1 for i in range(n - 2)
              if choices[i] == choices[i + 2] and choices[i] != choices[i + 1])
    real = [r for r in decisions if not str(_choice(r)).startswith('opener')]
    lats = [x for x in (_lat(r) for r in real) if x is not None]
    first3 = [round(x, 3) for x in lats[:3]]
    stuck_count = sum(1 for c in choices if str(c).startswith('recover'))
    # frame change after click decisions: frame_delta logged on the *next* record
    # belongs to the previous action, so pair consecutive records
    click_deltas = []
    for i in range(n - 1):
        if opt_type_of(choices[i]) == 'click' and decisions[i + 1].get('frame_delta') is not None:
            click_deltas.append(decisions[i + 1]['frame_delta'])
    guards = [r for r in records if r.get('event') == 'guard']
    kinds = Counter(g.get('kind') for g in guards)
    out.update({
        'minutes': round(span / 60.0, 2),
        'decisions_per_min': round(n / minutes, 1),
        'distinct_options': len(counts),
        'top3': [(c, round(v / n, 3)) for c, v in top3],
        'top_option_share': round(top3[0][1] / n, 3) if top3 else 0.0,
        'longest_streak': best,
        'alternation': round(alt / max(n - 2, 1), 3),
        'wait_share': round(sum(1 for c in choices if c == 'wait') / n, 3),
        'stuck_per_min': round(stuck_count / minutes, 2),
        'stuck_count': stuck_count,
        'refused': sum(1 for r in decisions if r.get('ok') is False or r.get('last_ok') is False),
        'ban_count': kinds.get('ban', 0),
        'wait_ban_count': sum(1 for g in guards if g.get('kind') == 'ban' and g.get('option') == 'wait'),
        'ban_skipped': kinds.get('ban_skipped', 0),
        'explore_count': sum(1 for c in choices if str(c).startswith('explore')),
        'recovery_fires': kinds.get('recovery_start', 0),
        'recovery_success': kinds.get('recovery_success', 0),
        'recovery_handback': kinds.get('recovery_handback', 0),
        'option_counts_by_type': _opt_counts(records) or None,
        'mean_frame_delta_after_click': (round(sum(click_deltas) / len(click_deltas), 3)
                                       if click_deltas else None),
        'latency_first3': first3,
        'latency_median': round(statistics.median(lats), 3) if lats else None,
    })
    out['loop'] = loop_flag({'decisions': n, 'alternation': out['alternation'],
                             'top_option_share': out['top_option_share']})
    out.update(phase3_metrics(records))
    return out


def opt_type_of(choice):
    c = str(choice)
    for prefix, t in (('aim and hold', 'aim'), ('right click', 'right click'),
                      ('hover ', 'hover'), ('burst ', 'burst'), ('tap ', 'tap'),
                      ('hold ', 'hold'), ('click ', 'click')):
        if c.startswith(prefix):
            return t
    return 'wait' if c == 'wait' else 'other'


# ---------------------------------------------------------------- Phase 3 metrics
#
# menu_clear_s needs per-turn frame_delta + phash, which agent.py only logs when a
# guard flag or the planner is on. Runs without those fields score None, never a guess.

STUCK_THRESHOLD = float(os.environ.get('GGA_STUCK_THRESHOLD', '1.0'))
_MENU_CLEAR_RUN = 5          # consecutive above-threshold deltas that count as "moving"


def _decision_rows(records):
    return [r for r in records
            if r.get('event') not in ('warmup', 'new_game', 'guard', 'options')
            and _choice(r) not in (None, '?')]


def menu_clear_metrics(decisions):
    """menu_clear_s: game time of the first turn starting a run of >=5 consecutive
    frame_delta > STUCK_THRESHOLD turns whose end-of-run phash differs from the
    first frame's. None when the run never happens or the fields are not logged."""
    n = len(decisions)
    if n < _MENU_CLEAR_RUN + 1:
        return {'menu_clear_s': None, 'menu_cleared': False,
                'menu_clear_note': 'too few decisions'}
    deltas = [r.get('frame_delta') for r in decisions]
    phashes = [r.get('phash') for r in decisions]
    if any(d is None for d in deltas) or any(p is None for p in phashes):
        return {'menu_clear_s': None, 'menu_cleared': False,
                'menu_clear_note': 'frame_delta/phash not logged (needs a guard flag or planner)'}
    first_ph = phashes[0]
    run = 0
    for i in range(1, n):
        run = run + 1 if deltas[i] is not None and deltas[i] > STUCK_THRESHOLD else 0
        if run >= _MENU_CLEAR_RUN:
            end = i
            if phashes[end] != first_ph:
                start = end - _MENU_CLEAR_RUN + 1
                return {'menu_clear_s': _elapsed(decisions[start]),
                        'menu_cleared': True, 'menu_clear_note': None}
            run = 0
    return {'menu_clear_s': None, 'menu_cleared': False,
            'menu_clear_note': 'screen never moved for 5 consecutive turns'}


def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * pct / 100.0
    lo, hi = int(pos), min(int(pos) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def planner_metrics(records, decisions):
    """Planner usage/quality from event='planner' rows and planner-source decisions."""
    events = [r for r in records if r.get('event') == 'planner']
    calls = len(events)
    ok = [e for e in events if e.get('ok')]
    lats = [e.get('latency_s') for e in events
            if isinstance(e.get('latency_s'), (int, float))]
    is_planner = [r.get('source') == 'planner' or r.get('opt_type') == 'planner'
                  for r in decisions]
    pdec = [r for r, p in zip(decisions, is_planner) if p]
    # click success: the next decision's frame_delta shows the screen moved
    succ = tot = 0
    for i in range(len(decisions) - 1):
        if not is_planner[i]:
            continue
        d = decisions[i + 1].get('frame_delta')
        if d is not None:
            tot += 1
            succ += d > STUCK_THRESHOLD
    ages = [r.get('planner_age_s') for r in pdec
            if isinstance(r.get('planner_age_s'), (int, float))]
    esc = sum(1 for r in records
              if r.get('event') == 'guard' and r.get('kind') == 'planner_escalate')
    fires = sum(1 for r in records
                if r.get('event') == 'guard' and r.get('kind') == 'recovery_start')
    return {
        'planner_calls': calls,
        'planner_parse_ok_rate': round(len(ok) / calls, 3) if calls else None,
        'planner_latency_median_s': round(statistics.median(lats), 3) if lats else None,
        'planner_latency_p95_s': (round(_percentile(lats, 95), 3) if lats else None),
        'planner_decisions': len(pdec),
        'planner_decision_share': (round(len(pdec) / len(decisions), 4)
                                   if decisions else None),
        'planner_click_success': (round(succ / tot, 3) if tot else None),
        'planner_click_checked': tot,
        'planner_age_median_s': round(statistics.median(ages), 3) if ages else None,
        'planner_escalations': esc,
        'planner_escalations_per_episode': (round(esc / fires, 3) if fires else None),
    }


def source_share_metrics(decisions):
    """Decision-source shares + worst script share over any trailing 40 turns."""
    n = len(decisions)
    if not n:
        return {}
    counts = Counter(str(r.get('source') or 'model') for r in decisions)
    shares = {k: round(v / n, 4) for k, v in counts.items()}
    window = deque(maxlen=40)
    worst = 0.0
    for r in decisions:
        window.append(str(r.get('source') or 'model'))
        if len(window) == 40:
            worst = max(worst, sum(s == 'script' for s in window) / 40.0)
    return {'source_shares': shares, 'max_script_share_40': round(worst, 4)}


def drex_latency_split(decisions):
    """Median decision latency while a planner call was in flight vs outside.

    A planner call is 'in flight' for the turn where planner_calls increments
    (the completion is observed on that decision record). Approximate but
    deterministic; 'unknown' when the run has no planner calls."""
    during, outside = [], []
    prev_calls = None
    for r in decisions:
        lat = _lat(r)
        cur = r.get('planner_calls')
        if cur is not None:
            if prev_calls is not None and cur > prev_calls and lat is not None:
                during.append(lat)
            elif lat is not None:
                outside.append(lat)
            prev_calls = cur
        elif lat is not None:
            outside.append(lat)
    if not during and not any(r.get('planner_calls') for r in decisions):
        return {'drex_latency_during_planner': 'unknown',
                'drex_latency_outside_planner': 'unknown'}
    return {
        'drex_latency_during_planner': (round(statistics.median(during), 3)
                                        if during else None),
        'drex_latency_outside_planner': (round(statistics.median(outside), 3)
                                         if outside else None),
    }


def menu_finder_metrics(records):
    """Menu-finder (branch c) stats; all None/0 when the finder never ran."""
    evs = [r for r in records if r.get('event') == 'menu_finder']
    proposals = sum(int(r.get('proposals', 1)) for r in evs
                    if isinstance(r.get('proposals', 1), int)) or len(evs)
    winners = sum(1 for r in evs if r.get('winner') or r.get('kind') == 'finder_win')
    saved = [r.get('clicks_saved') for r in evs
             if isinstance(r.get('clicks_saved'), (int, float))]
    return {
        'menu_finder_events': len(evs),
        'menu_finder_proposals': proposals if evs else 0,
        'menu_finder_win_share': (round(winners / len(evs), 3) if evs else None),
        'menu_finder_clicks_saved': (round(sum(saved), 1) if saved else None),
    }


def phase3_metrics(records):
    """All Phase-3 metrics for one game's agent_*.jsonl records."""
    decisions = _decision_rows(records)
    out = menu_clear_metrics(decisions)
    out.update(planner_metrics(records, decisions))
    out.update(source_share_metrics(decisions))
    out.update(drex_latency_split(decisions))
    out.update(menu_finder_metrics(records))
    return out
