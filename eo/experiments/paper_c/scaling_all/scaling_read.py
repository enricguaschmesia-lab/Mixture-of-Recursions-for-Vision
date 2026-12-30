"""How the scores of the one model grow with parameters, labels, training length and pretraining. The rules and sentences below were fixed on
30 December 2026, before any of these runs was scored (processor only; `mor` python -I).
usage: scaling_read.py [--runs DIR] [--existing FILE] [--out FILE] [--interim | --final]

One number per question, on the mean of the five validation rows, with a 95% interval; the noise is the spread between repeats, pooled over every
point that has repeats. A question is read only when all its runs are there; --interim lists what is there and gives no verdict;
--final also reads a question that lacks single repeats, as long as every point has a run, and names what is missing."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy import stats

BASE = Path('/data/enric/reports/paper_c/scaling_all_cards'); HERE = BASE / 'read'          # the same wherever the script lies
ROWS = ('ben/S2', 'ben/S1S2', 'pastis/map', 'cloudsen12/map', 'kurosiwo/map')
NAMES = {'ben/S2': 'BigEarthNet (S2)', 'ben/S1S2': 'BigEarthNet (S1 and S2)', 'pastis/map': 'crops', 'cloudsen12/map': 'clouds', 'kurosiwo/map': 'floods'}
PARAMS = {'p90': 88293312, 'today': 152015040, 'p400': 396888000}
three = lambda k, s=(42, 43, 44): [f'{k}_s{x}' for x in s]
#: every point: its runs. `today`, `same` (twice as long, same passes over the labels), len2_s42 and p400_s42 existed before.
POINTS = {'today': three('today', (42, 43, 44, 45, 46)), 'same': three('same'), 'p90': three('p90'), 'p400': three('p400'), 'lab1_8': ['lab1_8_s42'], 'lab1_4': three('lab1_4'), 'lab1_2': three('lab1_2'),
          'ben12': three('ben12'), 'lab1_2short': ['lab1_2short_s42'], 'lab1_4short': ['lab1_4short_s42'], 'len0.25': ['len0.25_s42'], 'len0.5': ['len0.5_s42'], 'len2': three('len2'),
          'img3300': three('img3300'), 'img9900': three('img9900'), 'img26400': three('img26400'), 'ser0': three('ser0'), 'ser1': three('ser1'), 'ser2': three('ser2'), 'ser4': three('ser4')}
PART2 = {'img330': ['img330_s42'], 'ben4': ['ben4_s42'], 'p400_ben12': three('p400_ben12'), 'p400_ser0': ['p400_ser0_s42'], 'p400_ser2': ['p400_ser2_s42'], 'p400_lab1_4': ['p400_lab1_4_s42'], 'p400_lab1_2': ['p400_lab1_2_s42'],
         'p400_len0.5': ['p400_len0.5_s42'], 'p400_len2': ['p400_len2_s42'], 'rand150': three('rand150'), 'benold': three('benold')}
#: question: (short name, kind, points in order with their x in doublings, unit, what it says when it helps / hurts / shows nothing, the last step in words)
LINE = {'parameters': ('More parameters', [('p90', np.log2(PARAMS['p90'])), ('today', np.log2(PARAMS['today'])), ('p400', np.log2(PARAMS['p400']))], 'per doubling of the parameters', 'from 150M to 400M'),
        'labels': ('More labels', [('lab1_8', -3.0), ('lab1_4', -2.0), ('lab1_2', -1.0), ('today', 0.0)], 'per doubling of the labels', 'from half of the labels to all'),
        'longer pretraining': ('More passes over the pretraining time series', [('ser1', 0.0), ('ser2', 1.0), ('ser4', 2.0), ('today', np.log2(7))], 'per doubling of the passes', 'from 4 passes to 7'),
        'more images': ('More pretraining images', [('img3300', np.log2(3300)), ('img9900', np.log2(9900)), ('img26400', np.log2(26400))], 'per doubling of the images', 'from 2.5 to 6.8 million images')}
#: what a reader must know beside the number, whatever it says
NOTE = {'longer pretraining': 'This covers 1 to 7 passes; more than today was not tried.',
        'more images': 'This covers 0.8 to 6.8 million images. Each was seen once, so more images also meant a longer training, and the two are not told apart.'}
STEP = {'longer task training': ('Longer training on the tasks', 'len2', 'today', 'twice as long against today')}
ALPHA_FIT = .05


def pooled(values, points):
    """Spread of one run around its point's mean, over every point with at least two runs: (sd, degrees of freedom)."""
    ss = df = 0.0
    for p, keys in points.items():
        y = np.array([values[k] for k in keys if k in values])
        if len(y) > 1: ss += ((y - y.mean()) ** 2).sum(); df += len(y) - 1
    return float(np.sqrt(ss / df)), int(df)


def contrast(values, plus, minus, s, df, level=.95):
    a, b = (np.array([values[k] for k in ks if k in values]) for ks in (plus, minus)); est = a.mean() - b.mean(); h = stats.t.ppf(.5 + level / 2, df) * s * np.sqrt(1 / len(a) + 1 / len(b))
    return dict(estimate=float(est), low=float(est - h), high=float(est + h), runs=[len(a), len(b)])


def welch(values, plus, minus):
    a, b = (np.array([values[k] for k in ks if k in values]) for ks in (plus, minus))
    if min(len(a), len(b)) < 2: return None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = stats.t.ppf(.975, df) * np.sqrt(va + vb); e = a.mean() - b.mean()
    return dict(estimate=float(e), low=float(e - h), high=float(e + h))


def line(values, pts, s, df):
    """Least squares over all runs, the pooled noise, and the test whether the points' means leave the line."""
    have = [(xx, np.array([values[k] for k in POINTS[p] if k in values])) for p, xx in pts]; x = np.concatenate([[xx] * len(v) for xx, v in have]); y = np.concatenate([v for _, v in have]); sx = ((x - x.mean()) ** 2).sum()
    b = ((x - x.mean()) * y).sum() / sx; h = stats.t.ppf(.975, df) * s / np.sqrt(sx); a = y.mean() - b * x.mean()
    lof = sum(len(v) * (v.mean() - a - b * xx) ** 2 for xx, v in have); d1 = len(pts) - 2
    return dict(estimate=float(b), low=float(b - h), high=float(b + h), runs=int(len(y)), p_straight=float(stats.f.sf(lof / d1 / s ** 2, d1, df)))


def word(r): return 'helps' if r['low'] > 0 else 'hurts' if r['high'] < 0 else 'no gain seen'
def num(v): return f'{v:+.2f}'.replace('-', '−')
def span(r): return f"{num(r['estimate'])} points [{num(r['low'])}, {num(r['high'])}]"


def sentence(name, r, what):
    w = word(r); verb = 'help' if name.startswith('More') else 'helps'
    if w == 'helps': return f"{name} {verb}: {span(r)} {what}."
    if w == 'hurts': return f"{name} {'hurt' if verb == 'help' else 'hurts'}: {span(r)} {what}."
    return f"{name}: no gain seen, {span(r)} {what}. The runs still allow a gain of up to {num(r['high'])} points{' per doubling' if what.startswith('per doubling') else ''}."


def read(values, points=None, final=False):
    """values: {run key: score}. Returns {question: result}; a question whose runs are not all there says which are missing.
    final: a question is also read without some of its repeats, if every point has a run (the two sides of a difference: two), and its text names them."""
    points = {**POINTS, **PART2} if points is None else points; s, df = pooled(values, points); out = {}
    def ready(miss, pts, least): return not miss or (final and all(sum(k in values for k in POINTS[p]) >= least for p in pts))
    def ending(q, miss): return (' ' + NOTE[q] if q in NOTE else '') + (' Read without ' + ', '.join(miss) + ', which did not finish.' if miss else '')
    for q, (name, pts, unit, last) in LINE.items():
        miss = [k for p, _ in pts for k in POINTS[p] if k not in values]
        if not ready(miss, [p for p, _ in pts], 1): out[q] = dict(open=True, missing=miss); continue
        r = line(values, pts, s, df); step = contrast(values, POINTS[pts[-1][0]], POINTS[pts[-2][0]], s, df); straight = r['p_straight'] >= ALPHA_FIT; use = r if straight else step
        text = sentence(name, use, unit if straight else last)
        if not straight: text += f" The curve is not straight (p = {r['p_straight']:.3f}), so its last step decides, not the line."
        text += ending(q, miss)
        out[q] = dict(open=False, decides='line' if straight else 'last step', line=r, last_step=step, word=word(use), text=text, missing=miss)
    for q, (name, plus, minus, what) in STEP.items():
        miss = [k for p in (plus, minus) for k in POINTS[p] if k not in values]
        if not ready(miss, (plus, minus), 2): out[q] = dict(open=True, missing=miss); continue
        r = contrast(values, POINTS[plus], POINTS[minus], s, df); w = welch(values, POINTS[plus], POINTS[minus]); text = sentence(name, r, 'for ' + what)
        if w and word(w) != word(r): text += f" With the noise of these runs alone the interval is [{num(w['low'])}, {num(w['high'])}], which would read \"{word(w)}\": the answer leans on the pooled noise."
        text += ending(q, miss)
        out[q] = dict(open=False, decides='difference', difference=r, own_noise=w, word=word(r), text=text, missing=miss)
    return dict(sd=s, df=df, questions=out)


def beside(rows, points=None):
    """What stands beside the five numbers and decides nothing. rows: {row or 'mean': {run key: score}}."""
    points = {**POINTS, **PART2} if points is None else points; out = dict(points={}, against_today={}, against_400M={}, rows_99={})
    for p, ks in points.items():
        k = [x for x in ks if x in rows['mean']]
        if k: out['points'][p] = dict(runs=len(k), planned=len(ks), mean={r: float(np.mean([rows[r][x] for x in k])) for r in ('mean',) + ROWS}, sd=float(np.std([rows['mean'][x] for x in k], ddof=1)) if len(k) > 1 else None)
    s, df = pooled(rows['mean'], points)
    for p in points:
        k = [x for x in points[p] if x in rows['mean']]; ref = 'p400' if p.startswith('p400_') else 'today'; b = [x for x in points[ref] if x in rows['mean']]
        if k and b and p != ref: out['against_400M' if ref == 'p400' else 'against_today'][p] = contrast(rows['mean'], k, b, s, df)
    for q, (plus, minus) in {**{q: (v[1], v[2]) for q, v in STEP.items()}, 'parameters': ('p400', 'today'), 'labels': ('today', 'lab1_2'), 'longer pretraining': ('today', 'ser1'), 'more images': ('img26400', 'img3300'), '12 times the BigEarthNet patches': ('ben12', 'today'), '12 times the BigEarthNet patches, 400M': ('p400_ben12', 'p400')}.items():
        if all(k in rows['mean'] for p in (plus, minus) for k in points[p]):
            out['rows_99'][q] = {r: {**(c := contrast(rows[r], points[plus], points[minus], *pooled(rows[r], points), level=.99)), 'clear': c['low'] > 0 or c['high'] < 0} for r in ROWS}
    ben = {k: (rows['ben/S2'][k] + rows['ben/S1S2'][k]) / 2 for k in rows['mean']}; sb, db = pooled(ben, points)
    for name, plus, minus in (('12 times the patches against today', 'ben12', 'today'), ('12 times the patches against today, 400M', 'p400_ben12', 'p400'), ('12 times the patches against the older version of today\'s', 'ben12', 'benold')):
        if all(k in ben for p in (plus, minus) for k in points[p]): out.setdefault('BigEarthNet, mean of its two rows', {})[name] = contrast(ben, points[plus], points[minus], sb, db)
    c = out.get('BigEarthNet, mean of its two rows', {}).get('12 times the patches against today')
    if c: out['the three runs on the older images are needed'] = word(c) != 'helps'
    return out


def bigearthnet(rows, old=None, points=None):
    """The sentence on 12 times the patches. `old`: {run key of today: (S2, S1 and S2)}, today's runs on the validation patches in the older version."""
    points = {**POINTS, **PART2} if points is None else points; ben = {k: (rows['ben/S2'][k] + rows['ben/S1S2'][k]) / 2 for k in rows['mean']}
    if any(k not in ben for p in ('ben12', 'today') for k in points[p]): return None
    c = contrast(ben, points['ben12'], points['today'], *pooled(ben, points)); t = sentence('More BigEarthNet patches', c, "on the mean of BigEarthNet's two rows, for 12 times the patches") + ' The added images come from the older version of the dataset'
    if old:
        d = np.array([np.mean(old[k]) - ben[k] for k in points['today']]); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)); t += f"; on validation images in that version today's five models change by {num(d.mean())} points [{num(d.mean() - h)}, {num(d.mean() + h)}]."
    else: t += '; how much that shifts the scores is not measured yet.'
    if word(c) != 'helps' and all(k in ben for k in points['benold']):
        e = contrast(ben, points['ben12'], points['benold'], *pooled(ben, points)); t += f" Against today's patches in their older version: {span(e)}."
    elif word(c) != 'helps': t += " Three runs on today's patches in their older version decide what this means."
    return dict(difference=c, word=word(c), text=t)


def planned(key):
    """Rows and exposures a run of the one model must show, from the plan: {task: (distinct labelled items, exposures)}."""
    k = key.rsplit('_s', 1)[0].removeprefix('p400_'); share = {'lab1_2': .5, 'lab1_4': .25, 'lab1_8': .125, 'lab1_2short': .5, 'lab1_4short': .25}.get(k, 1.0); length = {'lab1_2short': .5, 'lab1_4short': .25, 'len0.25': .25, 'len0.5': .5, 'len2': 2.0}.get(k, 1.0)
    ben = {'ben12': 237865, 'ben4': 80000}.get(k, 20000 * share); full = {'ben': (ben, 240000), 'pastis': (1200 * share, 28416), 'cloudsen12': (4000 * share, 200000), 'kurosiwo': (4000 * share, 108000)}
    return {t: (n, e * length) for t, (n, e) in full.items()}


def usable(rec):
    """Why a run is left out, or None: the start, the dose and the curves are judged before the scores are looked at (rcp_n6/sc/score_record.py writes them).
    Everything that can be recomputed from the record is recomputed here."""
    bad = []; sl = rec.get('start_loss') or {}; m, st, nb = (sl.get(k) or {} for k in ('measured', 'stored', 'neighbour')); limit = (sl.get('check') or {}).get('limit')
    if not m or set(m) - set(st) or set(m) - set(nb) or limit is None: bad.append('no start loss')
    else:
        d, dn = (max(abs(m[k] - o[k]) for k in m) for o in (st, nb))
        if limit > .005: bad.append(f'start loss: a limit of {limit} is wider than the plan allows')
        if d > limit or not sl.get('pass'): bad.append(f'start loss off by {d:.5f}, limit {limit}')
        if dn <= limit: bad.append(f'start loss: the neighbouring save fits as well ({dn:.5f}, limit {limit})')
    dose = rec.get('dose') or {}; exp, rows = dose.get('exposure') or {}, {'ben': dose.get('ben_rows'), **(dose.get('map_samples') or {})}
    if not dose.get('pass'): bad.append('dose not confirmed by its own check')
    for t, (n, e) in planned(rec['key']).items():
        if rows.get(t) is None or abs(rows[t] - n) > 6 * (t == 'ben'): bad.append(f'dose of {t}: {rows.get(t)} labelled items, planned {n:.0f}')
        if exp.get(t) is None or abs(exp[t] - e) > .01 * e: bad.append(f'dose of {t}: shown {exp.get(t)} times, planned {e:.0f}')
    if (rec.get('curves') or {}).get('normal') is not True: bad.append('curves not normal: ' + str((rec.get('curves') or {}).get('note')))
    if set(rec.get('scores') or {}) != set(ROWS): bad.append('not all five rows')
    return '; '.join(bad) or None


def load(runs, existing):
    rows = {r: {} for r in ('mean',) + ROWS}; left = {}
    recs = {k: {'scores': v} for k, v in json.load(open(existing))['runs'].items()} if existing else {}
    known = {k for ks in {**POINTS, **PART2}.values() for k in ks}
    for f in sorted(Path(runs).glob('*.json')):
        if f.name.endswith('.handover.json'): continue
        d = json.load(open(f))
        if d['key'] != f.stem or d['key'] not in known: raise SystemExit(f'{f.name}: key {d["key"]!r} is not a run of the plan')
        if d['key'] in recs: raise SystemExit(f"{f.name}: this run is already among the existing ones")
        why = usable(d)
        if why: left[d['key']] = why
        else: recs[d['key']] = d
    for k, d in recs.items():
        for r in ROWS: rows[r][k] = float(d['scores'][r])
        rows['mean'][k] = float(np.mean([d['scores'][r] for r in ROWS]))
    return rows, left


if __name__ == '__main__':
    A = argparse.ArgumentParser(); A.add_argument('--runs', default=str(HERE.parent / 'runs')); A.add_argument('--existing', default=str(HERE / 'existing.json')); A.add_argument('--out', default=str(HERE / 'scaling_read.json')); A.add_argument('--interim', action='store_true'); A.add_argument('--final', action='store_true'); a = A.parse_args()
    if a.interim and a.final: raise SystemExit('--interim gives no verdict and --final gives one: choose')
    rows, left = load(a.runs, a.existing); res = read(rows['mean'], final=a.final); res['beside'] = beside(rows); res['left out'] = left; res['runs'] = sorted(rows['mean'])
    for q, v in res['questions'].items(): print(f"{q}: " + ('open, waits for ' + ', '.join(v['missing']) if v['open'] else 'all its runs are there' if a.interim else v['text']))
    f = Path(a.runs).parent / 'benoldval.json'; b = bigearthnet(rows, json.load(open(f))['runs'] if f.exists() else None)
    if b and not a.interim: res['BigEarthNet'] = b; print('beside: ' + b['text'])
    if a.interim:
        res.pop('beside')
        for v in res['questions'].values():
            for k in ('text', 'word', 'line', 'last_step', 'difference', 'own_noise'): v.pop(k, None)
    print(f"noise of one run {res['sd']:.3f} points, {res['df']} degrees of freedom; left out: {left or 'none'}")
    json.dump(res, open(a.out, 'w'), indent=1, default=float)
