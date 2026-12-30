"""Faults planted in scaling_read.py itself: test_scaling_read.py must catch each one by a failed check; a test that crashes has caught nothing (processor only). Writes planted_faults.json."""
import json, subprocess, tempfile
from pathlib import Path
H = Path(__file__).resolve().parent; s = (H / 'scaling_read.py').read_text(); t = (H / 'test_scaling_read.py').read_text(); out = {}
F = (('a word that ignores the interval', "'helps' if r['low'] > 0", "'helps' if r['estimate'] > 0"), ('the noise of one run too small', "df += len(y) - 1", "df += len(y)"), ('a wrong point on the images\' line', "('img9900', np.log2(9900))", "('img9900', np.log2(6600))"), ('the wrong reference point', "'len2', 'today', 'twice", "'len2', 'same', 'twice"), ('the end reads a point that has no run', "final and all(", "final and any("),
     ('one repeat forgotten', "'len2': three('len2')", "'len2': three('len2', (42, 43))"), ('the labels in the wrong order', "('lab1_8', -3.0), ('lab1_4', -2.0)", "('lab1_8', -2.0), ('lab1_4', -3.0)"), ('the last step the wrong way round', "step = contrast(values, POINTS[pts[-1][0]], POINTS[pts[-2][0]], s, df)", "step = contrast(values, POINTS[pts[-2][0]], POINTS[pts[-1][0]], s, df)"),
     ('the neighbouring save never looked at', "if dn <= limit:", "if False:"), ('the dose of the maps never looked at', "if rows.get(t) is None or abs(rows[t] - n) > 6 * (t == 'ben'):", "if t == 'ben' and (rows.get(t) is None or abs(rows[t] - n) > 6):"),
     ('a bad record let through', "if why: left[d['key']] = why", "if False: left[d['key']] = why"))
for name, a, b in F:
    assert s.count(a) == 1, (name, s.count(a))
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'scaling_read.py').write_text(s.replace(a, b)); (Path(d) / 't.py').write_text(t.replace('4000', '600').replace('range(2000)', 'range(400)')); r = subprocess.run(['/data/enric/miniforge3/envs/mor/bin/python', '-I', str(Path(d) / 't.py')], capture_output=True, text=True)
    last = (r.stdout.strip().splitlines() or [''])[-1]; caught = r.returncode == 0 and ' FAILED: ' in last; out[name] = dict(caught=caught, by=last[:300] or r.stderr[-200:]); print('caught' if caught else 'MISSED', '|', name, '|', out[name]['by'][:170])
json.dump(out, open(H / 'planted_faults.json', 'w'), indent=1); raise SystemExit(0 if len(out) == len(F) and all(v['caught'] for v in out.values()) else 1)          # a fault without a result counts as missed
