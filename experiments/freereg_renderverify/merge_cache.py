"""Merge per-dataset correspondence caches into one split cache."""
import argparse
import pickle
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('inputs', type=Path, nargs='+')
    args = ap.parse_args()
    data = {}
    for p in args.inputs:
        with p.open('rb') as f:
            part = pickle.load(f)
        overlap = set(data) & set(part)
        if overlap:
            raise ValueError(f'duplicate datasets: {overlap}')
        data.update(part)
    with args.out.open('wb') as f:
        pickle.dump(data, f)
    print({k: len(v) for k, v in data.items()})


if __name__ == '__main__':
    main()
