"""Execution-bias calibration: where the object really lands vs where we aimed."""
import json
import os

PATH = os.path.join('harness', 'out', 'calib.json')


def load():
    try:
        with open(PATH) as f:
            return json.load(f)
    except Exception:
        return {'bx': 0.0, 'by': 0.0, 'n': 0}


def save(d):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, 'w') as f:
        json.dump(d, f, indent=1)


def update(d, dx, dy):
    n = d.get('n', 0)
    d['bx'] = (d.get('bx', 0.0) * n + dx) / (n + 1)
    d['by'] = (d.get('by', 0.0) * n + dy) / (n + 1)
    d['n'] = n + 1
    save(d)
    return d
