"""Call the compiled Lean checker."""
import json
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, 'lean', '.lake', 'build', 'bin', 'check')

PARAMS = {
    'wOpen': 85, 'wClosed': 0, 'gripN': 15000, 'rPlace': 60,
    'liftMin': 10, 'clearance': 50, 'placeSlack': 8, 'fingerDrop': 5, 'dropMin': 15, 'dropMax': 120,
    'wsXmin': -600, 'wsXmax': 600, 'wsYmin': -500, 'wsYmax': 500,
    'wsZmin': 850, 'wsZmax': 1600,
}


def check(scene_mm, plan_mm, params=None):
    payload = {'scene': scene_mm, 'plan': plan_mm, 'params': params or PARAMS}
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(payload, f)
        path = f.name
    try:
        out = subprocess.run([BIN, path], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(path)
    rows = {}
    admitted = False
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] == 'ROW':
            rows[' '.join(parts[1:-1])] = int(parts[-1])
        elif parts and parts[0] == 'ADMITTED':
            admitted = parts[1] == 'true'
    return admitted, rows
