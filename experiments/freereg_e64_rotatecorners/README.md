# freereg_e64_rotatecorners — E64-G0

Question: does rotating the cloud (and re-observing the ROI from several azimuths)
recover more *correct* object corners than raw 3-D plane fitting?

Four arms, same ROI (LB/RB on pair 0), all planes refitted on ORIGINAL points;
the view only decides which points take part:

| arm | what it is |
|---|---|
| A raw-3D | RANSAC planes on the ROI points |
| B native render | planes from the native rendered depth (2-D operator), mapped back to original ids |
| C 8 views | union of 8 azimuth renders, deduplicated by original point id |
| D repeat native | native view rendered 8 times (negative control; must equal B) |

Result (pair 0): D = B; C recovers 1 correct corner (same as A) but 49 false
positives from fragmented planes.  Conclusion: with this implementation rotation
is not the lever; the bottleneck is plane merging and corner validation.

Files: `e64_g0.py` (arms + metrics), `e64_g0.json`.

The image-side cleanup lives in `experiments/freereg_multiedge/e64_clean.py`
(`label_edges`, `nms_ridge`, `prune_spurs`, `visible_gate`).
