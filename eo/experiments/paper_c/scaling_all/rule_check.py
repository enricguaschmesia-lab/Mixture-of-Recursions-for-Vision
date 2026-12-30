"""The reading script's own error rates on made-up scores (processor only): how often each question reads "helps" or "hurts" with nothing there, how often at
least one of the five does, and the smallest true effect that it finds 4 times in 5. Noise of one run: the five stored runs of today. Writes rule_check.json."""
import importlib.util, json
from pathlib import Path
import numpy as np
from scipy import stats
H = Path(__file__).resolve().parent; spec = importlib.util.spec_from_file_location('sr', H / 'scaling_read.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
SD = json.load(open('/data/enric/reports/paper_c/scaling_all_cards/noise.json'))['m1_sd_of_mean']; ALL = {**S.POINTS, **S.PART2}; rng = np.random.default_rng(20261230); N = 20000
def scores(shift): return {k: 58.0 + shift.get(p, 0.0) + rng.normal(0, SD) for p, ks in ALL.items() for k in ks}
Q = list(S.LINE) + list(S.STEP); df = S.pooled(scores({}), ALL)[1]; n0 = {q: [] for q in Q}; some = 0
for _ in range(N):
    r = S.read(scores({}))['questions']; some += any(r[q]['word'] == 'helps' for q in Q)
    for q in Q: n0[q].append(r[q]['word'])
out = dict(sd=SD, degrees_of_freedom=df, rounds=N, at_least_one_false_helps=some / N, questions={})
for q in Q:
    if q in S.LINE:
        pts = S.LINE[q][1]; x = np.concatenate([[xx] * len(S.POINTS[p]) for p, xx in pts]); se = SD / np.sqrt(((x - x.mean()) ** 2).sum()); x0 = dict(pts).get('today', pts[-1][1]); shift = lambda e: {p: e * (xx - x0) for p, xx in pts if p != 'today'}
    else: a, b = (len(S.POINTS[p]) for p in S.STEP[q][1:3]); se = SD * np.sqrt(1 / a + 1 / b); shift = lambda e, p=S.STEP[q][1]: {p: e}
    e80 = float((stats.t.ppf(.975, df) + stats.t.ppf(.8, df)) * se); hit = np.mean([S.read(scores(shift(e80)))['questions'][q]['word'] == 'helps' for _ in range(4000)])
    out['questions'][q] = dict(helps_with_nothing_there=float(np.mean([w == 'helps' for w in n0[q]])), hurts_with_nothing_there=float(np.mean([w == 'hurts' for w in n0[q]])), smallest_effect_found_80=e80, share_found_at_that_effect=float(hit)); print(q, {k: round(v, 3) for k, v in out['questions'][q].items()})
print('at least one false "helps":', out['at_least_one_false_helps'], '| df', df, '| sd', round(SD, 3)); json.dump(out, open(H / 'rule_check.json', 'w'), indent=1)
