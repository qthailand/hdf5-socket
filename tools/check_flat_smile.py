"""Which smile + keystone model each flat-field profile of a camera was measured with.

A flat-field profile holds one value per slit row after the keystone crop, so it fits only the
smile + keystone model it was made with (rows = sensor rows - that model's keystone row margin).
This lists the flat profiles (``flatfield.json`` key: lines, keystone, smile model created) and
the smile models (current and history: created, row margin, rows left) of a camera folder, and
says for each flat which smile model it matches::

    python3 tools/check_flat_smile.py camera_profiles/genicam/fxo992MXGE-T_151498
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.smile.calibration import load_calibration  # noqa: E402


def smile_models(camera: Path) -> list[dict]:
    out = []
    for path in sorted((camera / 'smile').rglob('smile_model_bin*.npz')):
        try:
            cal = load_calibration(str(path))
        except Exception as exc:                       # a broken file is listed, not fatal
            out.append({'path': path, 'error': f"{type(exc).__name__}: {exc}"})
            continue
        top, bottom = cal.row_margin if getattr(cal, 'has_keystone', False) else (0, 0)
        height = int(cal.image_shape[0])
        out.append({'path': path, 'created': str(getattr(cal, 'created', '')), 'keystone': bool(cal.has_keystone),
                    'margin': (int(top), int(bottom)), 'height': height, 'rows': height - int(top) - int(bottom),
                    'current': 'history' not in path.parts})
    return out


def flat_profiles(camera: Path) -> list[dict]:
    out = []
    for path in sorted((camera / 'flatfield').rglob('flatfield.json')):
        try:
            data = json.loads(path.read_text(encoding='utf-8-sig'))
            key = data.get('key', {})
        except (OSError, ValueError) as exc:
            out.append({'path': path, 'error': str(exc)})
            continue
        out.append({'path': path, 'created_at': data.get('created_at'), 'lines': key.get('lines'),
                    'keystone': key.get('keystone_corrected'), 'margin': key.get('keystone_row_margin'),
                    'smile_created': key.get('smile_model_created'), 'smile_file': key.get('smile_model'),
                    'bin': key.get('camera_bin'), 'current': 'history' not in path.parts})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('camera', type=Path, help='camera_profiles/<backend>/<model>_<serial>')
    args = parser.parse_args(argv)
    camera = args.camera.resolve()
    smiles, flats = smile_models(camera), flat_profiles(camera)
    print(f"Smile models in {camera / 'smile'}:")
    for s in smiles:
        if 'error' in s:
            print(f"  {s['path'].relative_to(camera)}  ERROR {s['error']}")
            continue
        print(f"  {'*' if s['current'] else ' '} {s['path'].relative_to(camera)}  created {s['created']}  "
              f"keystone {s['keystone']}  margin {list(s['margin'])}  rows {s['rows']} of {s['height']}")
    print("  (* = in use: not in history/)")
    print(f"\nFlat-field profiles in {camera / 'flatfield'}:")
    current = [s for s in smiles if 'error' not in s and s['current']]
    for f in flats:
        if 'error' in f:
            print(f"  {f['path'].parent.relative_to(camera)}  ERROR {f['error']}")
            continue
        made_with = [s for s in smiles if 'error' not in s and f['smile_created']
                     and str(s['created']) == str(f['smile_created'])]
        fits = [s for s in current if s['rows'] == f['lines'] and str(s['created']) == str(f['smile_created'])]
        print(f"  {'*' if f['current'] else ' '} {f['path'].parent.relative_to(camera)}  created {f['created_at']}  "
              f"bin {f['bin']}  lines {f['lines']}  keystone {f['keystone']}  margin {f['margin']}  "
              f"smile model created {f['smile_created']} ({f['smile_file']})")
        if made_with:
            names = ', '.join(str(s['path'].relative_to(camera)) for s in made_with)
            print(f"      made with: {names}")
        else:
            print("      made with: a smile model that is not in this folder (current or history)")
        print(f"      {'fits the smile model in use' if fits else 'does NOT fit the smile model in use'}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
