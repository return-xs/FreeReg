"""Merge sharded candidate JSON files (dicts keyed by dataset|scene|q|t)."""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('inputs', type=Path, nargs='+')
    args = ap.parse_args()
    merged = {}
    for p in args.inputs:
        part = json.loads(p.read_text())
        overlap = set(merged) & set(part)
        if overlap:
            raise ValueError(f'duplicate keys across shards: {len(overlap)}')
        merged.update(part)
    args.out.write_text(json.dumps(merged) + '\n')
    print('merged pairs', len(merged))


if __name__ == '__main__':
    main()
