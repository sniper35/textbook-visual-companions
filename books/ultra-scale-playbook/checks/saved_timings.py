"""Keep the recorded timings when a check script is rerun.

The pages quote one recorded run. A rerun recomputes and tests everything, but writes the saved values of the timing fields
back unless the script is called with --retime (after which the numbers printed on the page must be updated too).
"""
import json, re, sys


def keep_saved(payload, js_path, section, keys):
    """Copy payload[section[0]][section[1]]...[key] from the saved data file for every timing key."""
    if '--retime' in sys.argv or not js_path.exists():
        return payload
    saved = json.loads(re.search(r'window\.\w+ = (.*);\s*$', js_path.read_text(encoding='utf-8'), re.S).group(1))
    new = payload
    for s in section:
        new, saved = new[s], saved[s]
    for k in keys:
        new[k] = saved[k]
    return payload
