"""Summarize saved paired predictions without running models."""
import json
from pathlib import Path
from statistics import median


def summarize(root):
    result = {}
    for path in sorted(root.glob('*/metrics.json')):
        data = json.loads(path.read_text())
        run = json.loads(path.with_name('run.json').read_text())
        a, b = data['samples'].values()
        gains = sum(y['rr'] and not x['rr'] for x, y in zip(a, b))
        losses = sum(x['rr'] and not y['rr'] for x, y in zip(a, b))
        edge_changes = data['edge_changes']
        affected = {key: sum(r['coverage'][key + '_total'] - r['coverage'][key + '_valid']
                             for r in edge_changes) for key in ('source', 'target')}
        changed_edges = {kind: {key: sum(v[key] for r in edge_changes for v in r['counts'][kind].values())
                                for key in ('count', 'scored', 'correct')}
                         for kind in ('added', 'removed')}
        result[path.parent.name] = dict(summary=data['summary'], pose_gains=gains, pose_losses=losses,
                                        affected=affected, changed_edges=changed_edges,
                                        scenes=sorted({p[0] for p in run['pairs']}),
                                        matching_median_ms={k: round(1000 * median(s[k] for s in run['matching_seconds']), 2)
                                                            for k in data['summary']})
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(summarize(parser.parse_args().root), ensure_ascii=False, indent=2))
