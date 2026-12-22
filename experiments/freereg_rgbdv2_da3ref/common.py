"""Shared paths/helpers for RGBDScenesV2 test FreeReg DA3+prune B reference."""
from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path

ROOT = Path('/home/data/return/paper_exam/FreeReg')
EXP = Path(__file__).resolve().parent
OUT = ROOT / 'output/freereg_rgbdv2_da3ref'
FEATURES = OUT / 'features'
MATCHES = OUT / 'matches'
TARGET_DEPTH = OUT / 'target_depth'
INPUTS_META = OUT / 'phase1_inputs.json'
FEATURES_META = FEATURES / 'features_meta.json'

R0_BASE = ROOT / 'output/freereg_coarsepose/rgbdv2'
R0_TARGET_DEPTH = R0_BASE / 'target_depth'
DA3_META = R0_BASE / 'da3_meta.json'
INFERENCE_MANIFEST = ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50_inference.json'
GT_MANIFEST = ROOT / 'output/freereg_coarsepose/manifests/rgbdv2_test_matchable_overlap50.json'

CONFIG_DIR = EXP / 'configs'
EXTRACT_CONFIG = CONFIG_DIR / 'rgbdv2_extract_union.yaml'
MATCH_CONFIGS = {
    'l246': CONFIG_DIR / 'rgbdv2_match_l246.yaml',
    'l046': CONFIG_DIR / 'rgbdv2_match_l046.yaml',
}
VARIANT_LAYERS = {'l246': [2, 4, 6], 'l046': [0, 4, 6]}
EXTRACT_LAYERS = [0, 2, 4, 6]
PRUNE_TAU = 0.3
PRUNE_GRID = 9
PRUNE_MIN_EDGES = 6
PRUNE_SEED = 2929
H = 480
W = 640


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj, indent=1):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=indent, allow_nan=False)
    tmp = p.with_name(p.name + f'.tmp{os.getpid()}')
    tmp.write_text(text)
    os.replace(tmp, p)


def read_json(path):
    return json.loads(Path(path).read_text())


def to_builtin(x):
    """Recursively convert numpy scalars/arrays to JSON-safe builtins."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def setup_import_paths():
    """Make experiment-local copied pipeline importable, then repo tools."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(EXP))


def ensure_output_path(path, forbid_r0=True):
    """Require resolved output path under repo output/ and outside frozen R0 base."""
    p = Path(path).resolve()
    out_root = (ROOT / 'output').resolve()
    try:
        p.relative_to(out_root)
    except ValueError:
        raise ValueError(f'output path must be under {out_root}, got {p}')
    if forbid_r0:
        r0 = R0_BASE.resolve()
        try:
            p.relative_to(r0)
        except ValueError:
            pass
        else:
            raise ValueError(f'output path must not be inside frozen R0 base {r0}: {p}')
    return p
