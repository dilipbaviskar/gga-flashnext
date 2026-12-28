import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import score_grounding as s

labels = json.loads((ROOT / 'experiments' / 'menu_frames' / 'labels.json').read_text())
KEYS = ('labeled_total', 'click_hits', 'click_scored_total', 'hit_rate',
        'trusted_click_hits', 'trusted_click_total', 'trusted_hit_rate',
        'key_correct', 'key_total', 'key_accuracy',
        'false_click_frames', 'negative_frame_total', 'false_click_rate',
        'wait_count', 'parsed_call_count', 'latency_median_s', 'latency_p95_s',
        'sweep_rank_median', 'sweep_within_24_share', 'sweep_within_96_share',
        'g1_verdict')

for d in sys.argv[1:]:
    payload = json.loads((ROOT / d / 'grounding_results.json').read_text())
    m = s.score(payload, labels)
    name = payload.get('model_name') if isinstance(payload, dict) else '?'
    print(f'=== {d}  ({name})')
    for k in KEYS:
        v = m[k]
        if isinstance(v, float):
            v = round(v, 3)
        print(f'  {k}: {v}')
