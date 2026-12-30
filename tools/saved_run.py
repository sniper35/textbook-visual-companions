"""Keep a page's recorded measurements when its checks script is rerun.

A page quotes one recorded run, and that run is kept. A rerun must therefore recompute and test
everything, yet write the recorded numbers back. Call this before the script writes its payload:

    keep_saved(payload, __file__, 'm3_gemm', 'trace/local_cpu_bench')

The named sections are the ones that hold timings. Their numbers come from assets/<unit>-data.js unless the script is run with
--retime (all of them) or --retime=<section>, after which the numbers printed on the page must be updated too. Everything outside them is written as computed.
A changed text, flag, key or length inside a section is not a timing, so it raises. Live numbers far from the recorded ones are
printed: one such rerun may be a busy machine, but if a quiet rerun shows them again the page's numbers do not reproduce.
"""
import json, re, sys
from pathlib import Path

FAR = 1.5


def keep_saved(payload, script, *sections):
    script = Path(script).resolve()
    data = script.parents[1] / 'assets' / (script.name.replace('_checks.py', '') + '-data.js')
    if '--retime' in sys.argv or not data.exists():
        return payload
    fresh = {a.split('=', 1)[1] for a in sys.argv if a.startswith('--retime=')}
    if fresh - set(sections):
        raise SystemExit(f'--retime= takes one of {sections}')
    saved = json.loads(re.search(r'window\.\w+\s*=\s*(.*?);?\s*$', data.read_text(encoding='utf-8'), re.S).group(1))
    for section in sections:
        if section in fresh:
            continue
        keys, new, old = section.split('/'), payload, saved
        for k in keys[:-1]:
            new, old = new[k], old[k]
        far = []
        new[keys[-1]] = _keep(new[keys[-1]], old[keys[-1]], section, far)
        if far:
            print(f'saved_run: {section}: {len(far)} live numbers are more than {FAR}x from the recorded run the page quotes, e.g.')
            for path, live, kept in sorted(far, key=lambda x: -max(x[1] / x[2], x[2] / x[1]))[:4]:
                print(f'    {path}: live {live:.4g}, recorded {kept:.4g}')
    return payload


def _keep(new, old, path, far):
    def fail(why):
        raise SystemExit(f'{path}: {why}. Rerun with --retime and update the page.')
    if isinstance(new, dict):
        if not isinstance(old, dict) or {str(k) for k in new} != set(old):
            fail('the recorded run has other keys')
        for k in new:
            new[k] = _keep(new[k], old[str(k)], f'{path}/{k}', far)
        return new
    if isinstance(new, (list, tuple)):
        if not isinstance(old, list) or len(new) != len(old):
            fail('the recorded run has another length')
        vals = [_keep(a, b, f'{path}/{i}', far) for i, (a, b) in enumerate(zip(new, old))]
        return type(new)(vals) if type(new) in (list, tuple) else vals
    if isinstance(old, (str, bool, type(None))) and new != old:
        fail(f'the recorded run has {old!r}, this one {new!r}')
    if isinstance(old, (int, float)) and not isinstance(old, bool) and new > 0 < old and max(new / old, old / new) > FAR:
        far.append((path, new, old))
    return old
