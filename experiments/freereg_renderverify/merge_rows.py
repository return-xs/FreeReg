"""Merge per-dataset evaluation JSON files (dict with a 'rows' mapping)."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('inputs', type=Path, nargs='+')
    args = ap.parse_args()
    rows = {}
    for p in args.inputs:
        d = json.loads(p.read_text())
        part = d.get('rows', d)
        overlap = set(rows) & set(part)
        if overlap:
            raise ValueError(f'duplicate pairs: {len(overlap)}')
        rows.update(part)
    args.out.write_text(json.dumps(dict(rows=rows)) + '\n')
    print('merged rows', len(rows))


if __name__ == '__main__':
    main()
