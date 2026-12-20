# Official LgEval check (val / CROHME2023_val, mode auto, 555 files)

LgEval (DPRL, https://gitlab.com/dprl/lgeval.git @ c94f6dd) was cloned and run **unpatched** on Python 3.13.

| | expression (exact) | structure |
|---|---|---|
| our `symlg_compare` | 116/555 = 20.90% | 190/555 = 34.23% |
| LgEval, `.lg` files as written by `--write-lg` | 81/555 = 14.59% | 135/555 = 24.32% |
| LgEval, path ids renamed to GT convention | 116/555 = 20.90% | 190/555 = 34.23% |

35 files are exact for us but incorrect for LgEval (none the other way). Single cause: the writer in
`src/geonesy/data/symlg.py` (`_ABBR`) names path ids `OA/OB/OI`, the ground truth uses
`OAbove/OBelow/OInside`, and LgEval matches symbols by that literal string. After renaming, both tools
agree on all 555 files. `src/` was not changed. Details and caveats: `official_eval.json`.

## Commands

```bash
S=/tmp/claude-0/s/072301340496/scratchpad          # scratch dir, outside the repo
G=/home/user/data/crohme23/TC11_CROHME23/SymLG/val/CROHME2023_val

git clone https://gitlab.com/dprl/lgeval.git $S/lgeval                 # c94f6dd2d965bb8faabf0680d1a4fde7761d76cc
git clone https://gitlab.com/dprl/msg_debug.git $S/lgeval/msg_debug    # dbadd74e..., as lgeval's `install` does
pip install --no-deps --target $S/pydeps mr4mp==2.5.0 parts==1.4.0     # pinned in lgeval/requirements.txt
mkdir -p $S/tools && cp run_evallg.py normalize_paths.py compare.py $S/tools/   # from this directory

cd /home/user/Geometric-Compositional-Learning
python scripts/evaluate.py --split val --subset CROHME2023_val --mode auto --write-lg $S/pred_lg

# official evaluation (what bin/fasteval runs: src/evallg.py <outDir> <gtDir>)
mkdir -p $S/work/Results_pred_lg && cd $S/work
python3 -I $S/tools/run_evallg.py $S/pred_lg $G            # -> Results_pred_lg/Summary.txt, RawMetrics.csv

# same predictions with GT path-id naming
python3 $S/tools/normalize_paths.py $S/pred_lg $S/pred_lg_gtpaths $G
mkdir -p Results_pred_lg_gtpaths
python3 -I $S/tools/run_evallg.py $S/pred_lg_gtpaths $G

# per-file comparison with geonesy.evaluation.metrics.symlg_compare
python3 $S/tools/compare.py pred_lg
python3 $S/tools/compare.py pred_lg_gtpaths

# one file, to see LgEval's diff lines
python3 -I $S/tools/run_evallg.py $S/pred_lg/form_049_E385.lg $G/form_049_E385.lg diff INTER
```

`compare.py` has the scratch path hard-coded in `S`; edit it if the scratch dir differs.

## Files

- `official_eval.json` – numbers, disagreeing files, examples, notes
- `lgeval_Summary_as_written.txt`, `lgeval_Summary_gt_path_names.txt` – LgEval's own summaries
- `per_file_as_written.json` – per-file official vs our result
- `run_evallg.py`, `normalize_paths.py`, `compare.py` – helper scripts used
