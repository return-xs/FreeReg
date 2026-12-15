# freereg_elemgraph — E14 element-node structural correspondence

Element = ONE structural node.  The node centroid is the 3D-3D correspondence
(the "a can's round rim is one point" rule); the element graph is matched
without being given identities; the pose comes from node centroids (Umeyama),
and only then is inside-element refinement attempted.

| file | role |
|---|---|
| `e14_nodes.py` | element definitions + per-modality node construction (code mapping table in `idea-stage/IDEA_REPORT_20261210_e14.md`) |
| `e14_match.py` | scale/rigid-invariant descriptors, type-preserving assignment enumeration, LOO centroid selection, Umeyama, cyclic corner matching |
| `e14_mit76.py` | driver: solver self-check, DA3 / render depth lift, refinement gate, 20 plane-consistent perturbations |

Run:

    PYTHONPATH=$PWD:/home/data/return/paper_exam/MatchAnything \
      python experiments/freereg_elemgraph/e14_mit76.py

Result: `e14_mit76.json`.  Design: `idea-stage/IDEA_REPORT_20261210_e14.md`.
