"""Planted results for scaling_read.py, before it sees a real one (processor only). Every check has a case that must fail. Writes test_scaling_read.json."""
import json, tempfile
from pathlib import Path
import numpy as np
from scipy import stats
import importlib.util
H = Path(__file__).resolve().parent; spec = importlib.util.spec_from_file_location('sr', H / 'scaling_read.py'); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
ALL = {**S.POINTS, **S.PART2}; rng = np.random.default_rng(20261230); SD = .425; out = {}; bad = []
def check(name, ok, note=''): out[name] = [bool(ok), str(note)]; print(('PASS ' if ok else 'FAIL ') + name, note); bad.extend([] if ok else [name])
def plant(shift, sd=SD, only=None):
    v = {k: 58.2 + shift.get(p, 0.0) + rng.normal(0, sd) for p, ks in ALL.items() for k in ks}; return {k: x for k, x in v.items() if only is None or k in only}
line_x = {q: {p: x for p, x in v[1]} for q, v in S.LINE.items()}
def world(q, slope):
    """a world in which question q moves by `slope` (a line, or a step) and nothing else does"""
    if q in S.LINE: x0 = line_x[q].get('today', max(line_x[q].values())); return {p: slope * (x - x0) for p, x in line_x[q].items() if p != 'today'}
    return {S.STEP[q][1]: slope}
# 1. each word for each question, large effects, both directions, and nothing there
for q in list(S.LINE) + list(S.STEP):
    for slope, want in ((2.5, 'helps'), (-2.5, 'hurts')):
        r = S.read(plant(world(q, slope)))['questions'][q]; check(f'{q}: planted {slope:+} reads "{want}"', r['word'] == want, r['text'])   # which of the two decides is tested in 2
    n = [S.read(plant({}))['questions'][q]['word'] for _ in range(4000)]; f = np.mean([w == 'helps' for w in n]); out[f'{q}: helps with nothing there'] = float(f); check(f'{q}: nothing there reads "helps" in {100 * f:.1f}% of 4,000 worlds (limit 5%)', f < .05)
# 2. a curve that bends: rises to today, then falls. The last step must decide
for q, w in (('parameters', {'p90': -3.0, 'p400': -3.0}), ('labels', {'lab1_8': -6.0, 'lab1_4': 3.0, 'lab1_2': 3.0}), ('longer pretraining', {'ser1': -6.0, 'ser2': 3.0, 'ser4': 3.0}), ('more images', {'img3300': -3.0, 'img9900': 3.0})):
    r = S.read(plant(w))['questions'][q]; check(f'{q}: a bent curve is decided by its last step', r['decides'] == 'last step' and r['word'] == 'hurts', r['text'])
r = [S.read(plant(world('labels', .8)))['questions']['labels']['decides'] for _ in range(2000)]; f = np.mean([x == 'last step' for x in r]); check(f'labels: a straight curve is called bent in {100 * f:.1f}% of 2,000 worlds (expected 5%)', .03 < f < .07)
# 3. a second writing of the numbers: general least squares with one mean per point outside the question
def second(v, q):
    pts = {p: [k for k in ks if k in v] for p, ks in ALL.items()}; pts = {p: ks for p, ks in pts.items() if ks}; keys = [k for ks in pts.values() for k in ks]; idx = {p: i for i, p in enumerate(pts)}; X = np.zeros((len(keys), len(pts))); y = np.array([v[k] for k in keys])
    for i, (p, k) in enumerate((p, k) for p, ks in pts.items() for k in ks): X[i, idx[p]] = 1
    beta, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ beta; df = len(y) - len(pts); s2 = res @ res / df
    if q in S.LINE:
        x = np.concatenate([[xx] * len(pts[p]) for p, xx in S.LINE[q][1]]); yy = np.concatenate([[v[k] for k in pts[p]] for p, _ in S.LINE[q][1]]); Z = np.c_[np.ones_like(x), x]; C = np.linalg.inv(Z.T @ Z); b = C @ Z.T @ yy; e, se = b[1], np.sqrt(s2 * C[1, 1])
    else:
        _, plus, minus, _ = S.STEP[q]; c = np.zeros(len(pts)); c[idx[plus]], c[idx[minus]] = 1, -1; e, se = c @ beta, np.sqrt(s2 * c @ np.linalg.inv(X.T @ X) @ c)
    h = stats.t.ppf(.975, df) * se; return e, e - h, e + h
gap = 0.0
for _ in range(300):
    v = plant({p: rng.normal(0, 1) for p in ALL}); R = S.read(v)['questions']
    for q in R: r = R[q].get('line') or R[q]['difference']; gap = max(gap, max(abs(a - b) for a, b in zip(second(v, q), (r['estimate'], r['low'], r['high']))))
check('a second writing gives the same numbers', gap < 1e-9, f'largest gap {gap:.1e}'); v = plant({}); w = dict(v); w['img26400_s42'] += .1; check('control: one run moved by 0.1 is seen by it', abs(second(w, 'more images')[0] - S.read(v)['questions']['more images']['line']['estimate']) > .01)
# 3b. which runs each number uses, written out here from the plan and not taken from the script: the weight of every single run in every estimate
l = lambda p: np.log2(p); k3 = lambda p: [f'{p}_s{x}' for x in (42, 43, 44)]; T5 = [f'today_s{x}' for x in (42, 43, 44, 45, 46)]
def slope(g): x = np.array([a for ks, a in g for _ in ks]); w = (x - x.mean()) / ((x - x.mean()) ** 2).sum(); return dict(zip([k for ks, _ in g for k in ks], w))
WANT = {'parameters': slope([(k3('p90'), l(88293312)), (T5, l(152015040)), (k3('p400'), l(396888000))]), 'labels': slope([(['lab1_8_s42'], -3), (k3('lab1_4'), -2), (k3('lab1_2'), -1), (T5, 0)]),
        'longer task training': {**{k: 1 / 3 for k in k3('len2')}, **{k: -1 / 5 for k in T5}}, 'longer pretraining': slope([(k3('ser1'), l(1)), (k3('ser2'), l(2)), (k3('ser4'), l(4)), (T5, l(7))]), 'more images': slope([(k3('img3300'), l(3300)), (k3('img9900'), l(9900)), (k3('img26400'), l(26400))])}
LAST = {'parameters': {**{k: 1 / 3 for k in k3('p400')}, **{k: -1 / 5 for k in T5}}, 'labels': {**{k: 1 / 5 for k in T5}, **{k: -1 / 3 for k in k3('lab1_2')}}, 'longer pretraining': {**{k: 1 / 5 for k in T5}, **{k: -1 / 3 for k in k3('ser4')}}, 'more images': {**{k: 1 / 3 for k in k3('img26400')}, **{k: -1 / 3 for k in k3('img9900')}}}
def est(v, q, part): x = S.read(v)['questions'][q]; return (x[part] if part in x else x['difference'])['estimate']
v = plant({}); wrong = []
for q in WANT:
    for part, want in (('line', WANT[q]),) + ((('last_step', LAST[q]),) if q in LAST else ()):
        b = est(v, q, part)
        for k in v: g = est({**v, k: v[k] + 1}, q, part) - b; wrong += [f'{q}/{part}/{k}: {g:.4f}'] if abs(g - want.get(k, 0.0)) > 1e-9 else []
check('every run has the weight the plan gives it, in every number', not wrong, wrong[:3])
P = json.load(open('/data/enric/reports/paper_c/scaling_all_cards/plan_runs.json')); planned = {r['key'] for r in P['runs'] if not r['key'].startswith('base_')} | set(T5) | set(k3('same')) | {'p400_s42', 'len2_s42'}; dropped = set(P['dropped'])
check('no dropped run is in the script', not dropped & {k for ks in ALL.values() for k in ks} and len(dropped) == 12)
check("the script's runs are the plan's list and what existed before", {k for ks in ALL.values() for k in ks} == planned, sorted({k for ks in ALL.values() for k in ks} ^ planned))
def is_open(v, q, final=True):
    try: return S.read(v, final=final)['questions'][q]['open']
    except Exception: return None          # a read that breaks down is not an open question
# 4. missing runs keep a question open, and only the ones it needs
v = plant({}); del v['img9900_s44']; R = S.read(v)['questions']; check('a missing run leaves only its question open', [q for q in R if R[q]['open']] == ['more images'] and R['more images']['missing'] == ['img9900_s44'])
F = S.read(v, final=True)['questions']['more images']; e = second(v, 'more images'); check('at the end it is read without the repeat, says so, and the number is the second writing\'s', not F['open'] and 'Read without img9900_s44, which did not finish.' in F['text'] and max(abs(a - b) for a, b in zip(e, (F['line']['estimate'], F['line']['low'], F['line']['high']))) < 1e-9, F['text'])
for k in ('img9900_s42', 'img9900_s43'): v.pop(k, None)
check('a point without any run stays open even at the end', is_open(v, 'more images') is True); v = plant({}); v.pop('len2_s43', None); ok = is_open(v, 'longer task training') is False; v.pop('len2_s44', None); check('a difference needs two runs a side, even at the end', ok and is_open(v, 'longer task training') is True)
R = S.read(plant({}))['questions']; check('the two pretraining questions always say what they do not cover', 'more than today was not tried' in R['longer pretraining']['text'] and 'the two are not told apart' in R['more images']['text'] and 'Read without' not in R['more images']['text'])
# 5. records: left out for a stated reason, and never silently
def good(k, y, **over):
    n = {t: v[0] for t, v in S.planned(k).items()}; e = {t: v[1] for t, v in S.planned(k).items()}
    return {**dict(key=k, scores={r: y for r in S.ROWS}, start_loss=dict(measured={'eval_single_loss': 5.10638, 'eval_temporal_loss': 5.79861}, stored={'eval_single_loss': 5.10640, 'eval_temporal_loss': 5.79868}, neighbour={'eval_single_loss': 5.1050, 'eval_temporal_loss': 5.8064}, **{'pass': True, 'check': {'limit': 5e-4}}),
            curves=dict(normal=True, note=''), dose=dict(exposure=e, ben_rows=n['ben'], map_samples={t: n[t] for t in ('pastis', 'cloudsen12', 'kurosiwo')}, **{'pass': True})), **over}
SL = good('ser1_s42', 58.0)['start_loss']; DO = good('ser1_s42', 58.0)['dose']; HALF = good('lab1_2_s42', 58.0)['dose']; TWICE = good('len2_s43', 58.0)['dose']
cases = {'fine': ({}, None), 'start loss off': ({'start_loss': {**SL, 'measured': {'eval_single_loss': 5.1064, 'eval_temporal_loss': 5.7995}}}, 'start loss off'), 'the neighbour fits too': ({'start_loss': {**SL, 'neighbour': SL['stored']}}, 'neighbouring save fits as well'), 'a limit too wide': ({'start_loss': {**SL, 'check': {'limit': .02}}}, 'wider than the plan'),
         'its own check failed': ({'start_loss': {**SL, 'pass': False}}, 'start loss off'), 'half of the labels': ({'dose': HALF}, 'dose of pastis: 600'), 'twice as long': ({'dose': TWICE}, 'planned 240000'), 'dose unconfirmed': ({'dose': {**DO, 'pass': False}}, 'not confirmed'), 'no dose': ({'dose': {}}, 'not confirmed'), 'no start loss': ({'start_loss': {}}, 'no start loss'),
         'curves': ({'curves': dict(normal=False, note='nan at 400')}, 'curves not normal'), 'a row missing': ({'scores': {r: 58 for r in S.ROWS[:4]}}, 'not all five rows')}
WANT_DOSE = {'lab1_8_s42': ((2500, 240000), (150, 28416), (500, 200000), (500, 108000)), 'lab1_4short_s42': ((5000, 60000), (300, 7104), (1000, 50000), (1000, 27000)), 'ben12_s43': ((237865, 240000), (1200, 28416), (4000, 200000), (4000, 108000)), 'p400_len2_s42': ((20000, 480000), (1200, 56832), (4000, 400000), (4000, 216000)), 'img26400_s42': ((20000, 240000), (1200, 28416), (4000, 200000), (4000, 108000)), 'p400_lab1_4_s42': ((5000, 240000), (300, 28416), (1000, 200000), (1000, 108000))}
check("the doses are the plan's (written out by hand)", all(tuple(S.planned(k).values()) == v for k, v in WANT_DOSE.items()), {k: tuple(S.planned(k).values()) for k, v in WANT_DOSE.items() if tuple(S.planned(k).values()) != v})
for n, (ch, want) in cases.items(): got = S.usable(good('ser1_s42', 58.0, **ch)); check(f'record "{n}"', (got is None) if want is None else (got is not None and want in got), got)
with tempfile.TemporaryDirectory() as d:
    d = Path(d); (d / 'runs').mkdir(); (d / 'e.json').write_text(json.dumps({'runs': {'today_s42': {r: 58 for r in S.ROWS}}}))
    (d / 'runs/ser1_s42.json').write_text(json.dumps(good('ser1_s42', 57.5))); (d / 'runs/ser2_s42.json').write_text(json.dumps(good('ser2_s42', 57.5, curves=dict(normal=False, note='x')))); (d / 'runs/ser1_s42.handover.json').write_text('{}')
    rows, left = S.load(d / 'runs', d / 'e.json'); check('the folder gives the good runs and names the left out one', sorted(rows['mean']) == ['ser1_s42', 'today_s42'] and list(left) == ['ser2_s42'])
    (d / 'runs/typo_s42.json').write_text(json.dumps(good('typo_s42', 1.0)))
    try: S.load(d / 'runs', d / 'e.json'); check('an unknown run stops the read', False)
    except SystemExit as e: check('an unknown run stops the read', True, e)
# 6. BigEarthNet's sentence in its branches
def rows_of(shift):
    base = plant({}); r = {x: dict(base) for x in ('mean',) + S.ROWS}
    for x in ('ben/S2', 'ben/S1S2'):
        for k in ALL['ben12']: r[x][k] += shift
    return r
old = {k: (56.0, 57.0) for k in ALL['today']}; t = {}
r = rows_of(6.0); t['gain'] = S.bigearthnet(r, old)['text']; t['gain, shift unknown'] = S.bigearthnet(r)['text']; r = rows_of(0.0); t['no gain'] = S.bigearthnet(r, old)['text']
for x in r:
    for k in ALL['benold']: r[x].pop(k)
t['no gain, runs to come'] = S.bigearthnet(r, old)['text']
check('BigEarthNet: a gain still names the older images and the shift', 'older version' in t['gain'] and 'change by' in t['gain'] and 'patches help:' in t['gain'], t['gain']); check('BigEarthNet: an unknown shift is said', 'not measured yet' in t['gain, shift unknown']); check('BigEarthNet: no gain is held against the older version', 'no gain seen' in t['no gain'] and 'in their older version:' in t['no gain'], t['no gain']); check('BigEarthNet: no gain waits for the three runs', 'decide what this means' in t['no gain, runs to come'])
# 7. no text claims more than its interval, over random worlds
n = 0
for _ in range(1500):
    for q, x in S.read(plant({p: rng.normal(0, .8) for p in ALL}, sd=rng.uniform(.2, .8)))['questions'].items():
        u = x['difference'] if 'difference' in x else x['line'] if x['decides'] == 'line' else x['last_step']; T = x['text'].split(' With the noise of these runs alone')[0]; claims = ' help' in T.split(':')[0], ' hurt' in T.split(':')[0], 'no gain seen' in T
        n += claims != (u['low'] > 0, u['high'] < 0, u['low'] <= 0 <= u['high'])
check('no sentence claims more or less than its interval (7,500 sentences)', n == 0, f'{n} wrong')
# 8. the five questions together
f = np.mean([any(x['word'] == 'helps' for x in S.read(plant({}))['questions'].values()) for _ in range(4000)]); out['at least one false "helps" over the five'] = float(f); check(f'at least one false "helps" in {100 * f:.1f}% of 4,000 empty worlds (the plan says about 15%)', .12 < f < .18)
out['failed'] = bad; json.dump(out, open(H / 'test_scaling_read.json', 'w'), indent=1); print('ALL PASS' if not bad else f'{len(bad)} FAILED: {bad}')
