import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import nested_cv_pipeline as rp

FEEL = {1: "amazed", 2: "excited", 3: "bored", 4: "happy", 5: "sad", 6: "angry", 7: "confident",
        8: "curious", 9: "grateful", 10: "nervous", 11: "proud", 12: "relaxed", 13: "surprised",
        14: "lonely", 15: "hopeful"}
NICE = {"heart_rate_final": "Heart rate", "sbp_final": "Systolic BP", "dbp_final": "Diastolic BP",
        "oxygen_final": "SpO2", "respiration_final": "Respiratory rate", "temperature_final": "Skin temperature",
        "steps_final": "Step count", "pulse_pressure": "Pulse pressure", "map": "Mean arterial pressure",
        "hr_temp_ratio": "HR / temperature", "hr_resp_ratio": "HR / respiratory rate",
        "hr_lag1": "HR, previous record", "hr_diff_sq": "HR change squared",
        "hr_rolling_mean3": "HR, rolling mean (3)", "hours_since_prev": "Hours since previous record",
        "feeling_count": "Number of feelings", "impact_count": "Number of impact factors",
        "age": "Age", "male": "Sex (male)", "bmi": "BMI", "prev_record_count": "Previous records (n)",
        "prev_days_count": "Previous report days (n)", "feeling_count_lag1": "Number of feelings, previous record"}
GROUP_LABEL = {"EMA": "EMA self-report", "SENSOR": "Sensor", "DEMO": "Demographic / follow-up"}


def nice(c):
    if c.startswith("feeling_") and c[8:].isdigit():
        return f"Feeling: {FEEL[int(c[8:])]}"
    if c.startswith("impact_") and c[7:].isdigit():
        return f"Impact factor {c[7:]}"
    if c.endswith("_user_z"):
        return NICE.get(c[:-7], c[:-7]) + " (within-person z)"
    return NICE.get(c, c)


def one_fold(rep, fold, tr, te, X, y, cols, grp_of, sel, n_perm, seed_base):
    best = max((k for k in sel if not k.startswith("_")), key=lambda k: sel[k]["inner_f1"])
    params, thr = sel[best]["params"], sel[best]["inner_thr"]
    est = rp.build_est(best, params, 1000 * rep + fold)
    Xtr, Xte = X[tr][:, :], X[te][:, :]
    est.fit(Xtr, y[tr])
    yte = y[te]
    base = rp.mf1(yte, (est.predict_proba(Xte)[:, 1] >= thr).astype(int))
    rng = np.random.default_rng(seed_base + 1000 * rep + fold)
    rows = []

    def drop(idx_cols):
        d = []
        for _ in range(n_perm):
            Xp = Xte.copy()
            perm = rng.permutation(len(te))
            Xp[:, idx_cols] = Xte[perm][:, idx_cols]  # columns of a group are permuted jointly
            d.append(base - rp.mf1(yte, (est.predict_proba(Xp)[:, 1] >= thr).astype(int)))
        return float(np.mean(d))

    for j, c in enumerate(cols):
        rows.append(dict(rep=rep, fold=fold, kind="feature", name=c, group=grp_of[c], drop=drop([j])))
    for gname in sorted(set(grp_of[c] for c in cols)):
        idx = [j for j, c in enumerate(cols) if grp_of[c] == gname]
        rows.append(dict(rep=rep, fold=fold, kind="group", name=gname, group=gname, drop=drop(idx)))
    return rows, dict(rep=rep, fold=fold, model=best, base_macro_f1=base)


def summarize(d):
    return (d.groupby(["name", "group"])["drop"]
            .agg(mean="mean", p025=lambda s: s.quantile(.025), p975=lambda s: s.quantile(.975),
                 frac_positive=lambda s: (s > 0).mean())
            .reset_index().sort_values("mean", ascending=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--res", default="results/E1_participant_grouped")
    ap.add_argument("--featset", default="ALL")
    ap.add_argument("--n-perm", type=int, default=30)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    res = Path(a.res)
    cfg = json.loads((res / "run_config.json").read_text())

    df, F, groups = rp.build_features(rp.load_data(a.data))
    keep, y_all = rp.select_records(df, cfg)
    df, F, y = df[keep].reset_index(drop=True), F[keep].reset_index(drop=True), y_all[keep]
    g = df["user_id"].to_numpy()

    cols = cfg["featsets"][a.featset]
    grp_of = {}
    for gname, gcols in groups.items():
        for c in gcols:
            grp_of[c] = gname
    X = F[cols].to_numpy(float)

    sels = {}
    with open(res / "selections.jsonl") as f:
        for line in f:
            s = json.loads(line)
            if s["featset"] == a.featset:
                sels[(s["rep"], s["fold"])] = s["selections"]

    tasks = []
    for rep in range(cfg["repeats"]):
        cv = rp.make_cv(cfg["scenario"], cfg["outer_k"], rep)
        for fold, (tr, te) in enumerate(rp.cv_split(cv, F, y, g)):
            if (rep, fold) in sels:
                tasks.append((rep, fold, tr, te))
    print(f"{len(tasks)} outer folds, {len(cols)} features, {a.n_perm} permutations")
    out = Parallel(n_jobs=a.n_jobs, verbose=5)(
        delayed(one_fold)(rep, fold, tr, te, X, y, cols, grp_of, sels[(rep, fold)], a.n_perm, 7)
        for rep, fold, tr, te in tasks)
    d = pd.DataFrame([r for o in out for r in o[0]])
    m = pd.DataFrame([o[1] for o in out])
    m.to_csv(res / "importance_selected_models.csv", index=False)
    sf = summarize(d[d.kind == "feature"]); sf.insert(1, "label", sf["name"].map(nice))
    sg = summarize(d[d.kind == "group"])
    sf.round(4).to_csv(res / "importance_features.csv", index=False)
    sg.round(4).to_csv(res / "importance_groups.csv", index=False)
    print("\nSelected models:", m["model"].value_counts().to_dict())
    print("\nGROUPS:\n", sg.round(4).to_string(index=False))
    print(f"\nTOP {a.top} FEATURES:\n", sf.head(a.top).round(4).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        col = {"EMA": "#2F6DB5", "SENSOR": "#D1495B", "DEMO": "#7A7A7A"}
        t = sf.head(a.top).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1))
        ax.errorbar(t["mean"], range(len(t)), xerr=[t["mean"] - t["p025"], t["p975"] - t["mean"]],
                    fmt="none", ecolor="#999", capsize=2, lw=1)
        ax.scatter(t["mean"], range(len(t)), c=[col[x] for x in t["group"]], zorder=3, s=28)
        ax.set_yticks(range(len(t))); ax.set_yticklabels(t["label"], fontsize=9)
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_xlabel("Decrease in Macro-F1 when permuted")
        for k, v in col.items():
            ax.scatter([], [], c=v, label=GROUP_LABEL[k])
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(res / "importance_features.png", dpi=300, bbox_inches="tight")
        fig, ax = plt.subplots(figsize=(5, 2))
        t = sg.iloc[::-1]
        ax.barh(range(len(t)), t["mean"], color=[col[x] for x in t["name"]],
                xerr=[t["mean"] - t["p025"], t["p975"] - t["mean"]], capsize=3)
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels([GROUP_LABEL[x] for x in t["name"]])
        ax.axvline(0, color="#333", lw=0.8); ax.set_xlabel("Decrease in Macro-F1 (group permuted)")
        fig.tight_layout(); fig.savefig(res / "importance_groups.png", dpi=300, bbox_inches="tight")
        print(f"\nFigures: {res}/importance_features.png, importance_groups.png")
    except Exception as e:
        print("Figure could not be drawn:", e)


if __name__ == "__main__":
    main()
