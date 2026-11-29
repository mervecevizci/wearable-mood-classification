import argparse
import subprocess
import sys
from pathlib import Path

PY = sys.executable
HERE = Path(__file__).resolve().parent
RES = "results"

# Reduced search for the outcome-threshold sensitivity analysis (E3; Table 2, footnote a)
LIGHT = ["--featsets", "EMA", "SENSOR", "SENSOR_EMA", "--models", "LR", "BernoulliNB", "RF", "ET", "SVC",
         "--repeats", "3", "--trials", "20"]
FULL = ["--repeats", "5", "--trials", "30"]

EXPERIMENTS = {
    # E1: main analysis, participant-grouped nested CV (Scenario I), all feature sets
    "E1": [("E1_participant_grouped", ["--scenario", "S1", *FULL])],
    # E2: same design under record-level partitioning (Scenario II)
    "E2": [("E2_record_level", ["--scenario", "S2", *FULL])],
    # E3: outcome threshold
    "E3": [("E3_cut5", ["--scenario", "S1", "--cutoff", "5", *LIGHT]),
           ("E3_cut7", ["--scenario", "S1", "--cutoff", "7", *LIGHT]),
           ("E3_extremes", ["--scenario", "S1", "--exclude-middle", *LIGHT])],
    # E4: data quality
    "E4": [("E4_unique_sensor", ["--scenario", "S1", "--unique-sensor",
                                 "--featsets", "EMA", "SENSOR", "SENSOR_EMA", *FULL]),
           ("E4_min3_records", ["--scenario", "S1", "--min-records", "3",
                                "--featsets", "EMA", "SENSOR", "SENSOR_EMA", *FULL])],
    # E6: prespecified arousal outcome; feelings are NOT used as predictors
    "E6": [("E6_arousal", ["--scenario", "S1", "--target", "arousal",
                           "--featsets", "SENSOR", "SENSOR_DEMO_NF", "IMPACTS", "SENSOR_IMPACTS", *FULL])],
}
ORDER = ["E1", "E2", "E3", "E4", "E5", "E6", "importance", "threshold050"]


def run(cmd):
    print("\n>>>", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd], cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"ERROR: command failed ({r.returncode})")


def experiment(name, data, n_jobs):
    if name == "check":
        run([PY, "nested_cv_pipeline.py", data, "--out", f"{RES}/quick_check", "--quick", "--n-jobs", n_jobs])
        run([PY, "analyze_results.py", f"{RES}/quick_check", "--B", "200"])
        return
    if name == "E5":  # mixed-effects and GEE models (participants with >= 3 records)
        run([PY, "mixed_models.py", data, "--out", f"{RES}/E5_mixed_models", "--min-records", "3"])
        return
    if name == "importance":  # permutation importance for the ALL feature set of E1
        run([PY, "permutation_importance.py", data, "--res", f"{RES}/E1_participant_grouped",
             "--featset", "ALL", "--n-perm", "30", "--n-jobs", n_jobs])
        return
    if name == "threshold050":  # fixed-threshold (0.50) sensitivity analysis of E1
        run([PY, "analyze_results.py", f"{RES}/E1_participant_grouped", "--policy", "t050"])
        return
    for out, args in EXPERIMENTS[name]:
        run([PY, "nested_cv_pipeline.py", data, "--out", f"{RES}/{out}", *args, "--n-jobs", n_jobs])
        run([PY, "analyze_results.py", f"{RES}/{out}"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the experiments of the paper.")
    ap.add_argument("target", nargs="?", default="list", help="list | check | all | " + " | ".join(ORDER))
    ap.add_argument("--data", default="data/data.xlsx", help="input table (.xlsx or .csv)")
    ap.add_argument("--n-jobs", default="-1", help="parallel jobs (default: all cores)")
    a = ap.parse_args()
    if a.target == "list":
        print("Experiments:", ", ".join(ORDER), "| or: all, check")
    elif a.target == "all":
        for name in ORDER:
            experiment(name, a.data, a.n_jobs)
    elif a.target in ORDER or a.target == "check":
        experiment(a.target, a.data, a.n_jobs)
    else:
        sys.exit(f"Unknown experiment: {a.target}. Use 'list'.")
