"""Export every per-cell and per-stage result of the DAPR study into one folder (read-only, CPU).

Run on CARC from the repository (about a minute):
    cd /project2/xiangren_1987/grp26-mfr-dpo && source ~/mfr_env.sh
    python scripts/export_results.py        # writes ~/dapr_results_export and ~/dapr_results_export.tar.gz
Run folders the user cannot read (other people's runs) are skipped.
"""
import glob, json, os, sys, tarfile
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{REPO}/src")
import pandas as pd

_glob = glob.glob
def _readable(path):   # skip teammates' folders we cannot read
    run = path
    while run and not os.path.exists(os.path.join(run, "settings.json")) and run != os.path.dirname(run):
        if os.path.basename(os.path.dirname(run)) in ("runs", "joint_runs"): break
        run = os.path.dirname(run)
    target = os.path.join(run, "settings.json")
    return os.access(path, os.R_OK) and (not os.path.exists(target) or os.access(target, os.R_OK))
glob.glob = lambda p, *a, **k: [x for x in _glob(p, *a, **k) if _readable(x)]
import mfr_analysis, mfr_stats  # noqa: E402

OUT = os.path.expanduser("~/dapr_results_export"); os.makedirs(OUT, exist_ok=True)
STUDIES = {"qwen15b": f"{REPO}/artifacts", "llama3b": f"{REPO}/artifacts_llama32_3b",
           "qwen7b_5task": f"{REPO}/artifacts_qwen7b_5task", "reversal_qwen15b": f"{REPO}/artifacts_reversal"}

def save(frame, name):
    frame.to_csv(os.path.join(OUT, name), index=False); print(f"{name:55s} {len(frame):6d} rows")

for study, root in STUDIES.items():
    if not os.path.isdir(root): continue
    try:
        runs = mfr_analysis.load_runs(root, quiet=True, completed_only=True)
        runs["method"] = runs["method"].astype(str)
        save(runs.drop(columns=[c for c in ("order",) if c in runs]), f"{study}_validation_per_stage.csv")
        save(mfr_stats.cell_metrics(runs), f"{study}_validation_cells.csv")
        save(mfr_analysis.cost_table(runs), f"{study}_cost.csv")
    except Exception as error: print(study, "validation:", error)
    for sub in ("runs", "joint_runs"):
        try:
            locked = mfr_analysis.load_locked_test(root, subdir=sub)
            locked["method"] = locked["method"].astype(str)
            tag = "" if sub == "runs" else "_joint"
            save(locked, f"{study}_locked_per_stage{tag}.csv")
            save(mfr_stats.cell_metrics(locked), f"{study}_locked_cells{tag}.csv")
            if study == "qwen7b_5task" and sub == "runs":
                save(mfr_stats.cell_metrics(locked, upto_stage=3), f"{study}_locked_cells_first3.csv")
        except Exception as error: print(study, sub, "locked:", error)
    # generation: safety, IFEval, judges
    rows = []
    for path in glob.glob(f"{root}/*/*/generation/*/safety/summary.csv") + glob.glob(f"{root}/base_model/*/generation/*/safety/summary.csv"):
        run = path.split("/generation/")[0]; s = json.load(open(f"{run}/settings.json"))
        f = pd.read_csv(path); f.insert(0, "run_name", s["run_name"]); f.insert(1, "method", s["method"])
        f.insert(2, "gen_dir", path.split("/generation/")[1].split("/")[0]); rows.append(f)
    if rows: save(pd.concat(rows), f"{study}_safety.csv")
    rows = []
    for folder in glob.glob(f"{root}/*/*/generation/final_eval/ifeval") + glob.glob(f"{root}/base_model/*/generation/final_eval/ifeval"):
        run = folder.split("/generation/")[0]; s = json.load(open(f"{run}/settings.json"))
        for path in glob.glob(f"{folder}/**/*.json", recursive=True):
            try: res = json.load(open(path)).get("results", {}).get("ifeval")
            except Exception: continue
            if isinstance(res, dict):
                rows.append({"run_name": s["run_name"], "method": s["method"], **{k: v for k, v in res.items() if isinstance(v, (int, float))}}); break
    if rows: save(pd.DataFrame(rows), f"{study}_ifeval.csv")
    rows = []
    for path in glob.glob(f"{root}/*/*/generation/**/judges/**/summary.csv", recursive=True):
        run = path.split("/generation/")[0]; s = json.load(open(f"{run}/settings.json"))
        f = pd.read_csv(path); f.insert(0, "run_name", s["run_name"]); f.insert(1, "judge_dir", os.path.dirname(path).split("/generation/")[1]); rows.append(f)
    if rows: save(pd.concat(rows), f"{study}_judge.csv")
    rows = []
    for path in glob.glob(f"{root}/runs/*/gradient_conflict*/**/*.csv", recursive=True) + glob.glob(f"{root}/runs/*/*/gradient_conflict*.csv"):
        f = pd.read_csv(path); f.insert(0, "source", os.path.relpath(path, root)); rows.append(f)
    if rows: save(pd.concat(rows), f"{study}_gradient_conflict.csv")

# anchor-direction analysis and the job list, if present
import shutil
for study, root in STUDIES.items():
    src = f"{root}/analysis/anchor_direction_all.csv"
    if os.path.exists(src): shutil.copy(src, os.path.join(OUT, f"{study}_anchor_direction_all.csv")); print("copied", src)

tar = OUT + ".tar.gz"
with tarfile.open(tar, "w:gz") as t: t.add(OUT, arcname=os.path.basename(OUT))
print("\nWrote", tar)
