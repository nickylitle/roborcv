# Gold set: Larg v Supernova (nhrl_oct26_12lb W-11), hand-checked

Ground truth to check the tracker against. Run the scripts from the repo root.

- `labels.jsonl`: 520 labels, one every 0.5 s of the Overhead-High camera. Each is a top-down crop
  centred on the tracker's position, labelled blind (shuffled) by a Fable agent: which robot is at
  the centre, its front direction, upside down, touching, airborne. `index.json` maps each crop to
  its fight time and robot; `robots.md` describes how each robot looks (Larg: front is the apex of
  the teal V; Supernova: front is the drum end).
- `score.py`: scores a saved track (identity, heading) against the labels. `offsets.py`: heading
  offsets. `mkcrops.py`: makes the crops and contact sheets again (needs the video; the sheets
  themselves are not kept here).
- `oh_gt.npz`: the hand-checked overhead track. `gtscore.py` scores a fight's final multi-camera output
  against it; `gt1.py` a single camera after relabelling.
- `dvscore.py`: scores an export's hit velocity changes against straight lines through the
  hand-checked positions (catches misses of several m/s; see its docstring for what it ignores).

Results when made (6 Dec 2026): right robot in 503 of 520 crops (16 misses are contacts, where both
tracks share one blob by design; 1 real slip at 67.5 s); heading 7.8 deg (Larg) and 4.5 deg
(Supernova) median error, 93 to 95% within 20 deg. The scripts were written as scratch tools, so
expect to adjust paths or arguments.
