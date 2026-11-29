import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--B", type=int, default=2000, help="bootstrap resamples of participants")
ap.add_argument("--policy", default="youden", choices=["youden", "t050"])
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
d = Path(a.folder)
sfx = "" if a.policy == "youden" else f"_{a.policy}"
cfg = json.loads((d / "run_config.json").read_text())
fm = pd.read_csv(d / "fold_metrics.csv")
pr = pd.read_csv(d / "oof_predictions.csv")
comp = pd.read_csv(d / "fold_composition.csv")
rng = np.random.default_rng(a.seed)


def wmacro_f1(y, yhat, w):
    out = []
    for c in (0, 1):
        tp = np.sum(w * ((yhat == c) & (y == c)))
        fp = np.sum(w * ((yhat == c) & (y != c)))
        fn = np.sum(w * ((yhat != c) & (y == c)))
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))


users = np.sort(pr["user_id"].unique())
uidx = {u: i for i, u in enumerate(users)}
BOOT = rng.integers(0, len(users), size=(a.B, len(users)))
BOOT_W = np.stack([np.bincount(b, minlength=len(users)) for b in BOOT])  # (B, n_users) resampling weights


def pooled_stats(sub):
    reps = sorted(sub["rep"].unique())
    point, users_acc, uw_f1 = [], [], []
    boot = np.zeros(a.B)
    for r in reps:
        s = sub[sub["rep"] == r]
        y, yh = s["y"].to_numpy(), s["pred"].to_numpy()
        ui = s["user_id"].map(uidx).to_numpy()
        point.append(wmacro_f1(y, yh, np.ones(len(y))))
        acc_u = pd.Series(y == yh).groupby(ui).mean()
        users_acc.append(acc_u.mean())
        n_u = np.bincount(ui, minlength=len(users))
        uw_f1.append(wmacro_f1(y, yh, 1.0 / n_u[ui]))
        W = BOOT_W[:, ui]  # (B, n_rows)
        boot += np.array([wmacro_f1(y, yh, W[b]) for b in range(a.B)])
    boot /= len(reps)
    return dict(pooled_macro_f1=np.mean(point), ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                user_mean_accuracy=np.mean(users_acc), user_weighted_macro_f1=np.mean(uw_f1)), boot


# ------------------------------------------------------------------ performance
P = pr[pr["policy"] == a.policy]
F = fm[fm["policy"] == a.policy]
perf, boots = [], {}
for (fs, me), sub in P.groupby(["featset", "method"]):
    st, bt = pooled_stats(sub)
    boots[(fs, me)] = bt
    f = F[(F.featset == fs) & (F.method == me)]
    perf.append(dict(featset=fs, method=me, fold_mean=f.macro_f1.mean(), fold_sd=f.macro_f1.std(),
                     auc=f.auc.mean(), sensitivity=f.sensitivity.mean(), specificity=f.specificity.mean(),
                     n_folds=len(f), **st))
perf = pd.DataFrame(perf).sort_values(["featset", "pooled_macro_f1"], ascending=[True, False])
perf.round(4).to_csv(d / f"table_performance{sfx}.csv", index=False)

# ------------------------------------------------------------------ comparisons
n_tr = comp["n_train"].mean(); n_te = comp["n_test"].mean()


def nb_test(diffs):
    n = len(diffs); m = diffs.mean(); v = diffs.var(ddof=1)
    if v == 0:
        return m, np.nan, np.nan
    t = m / np.sqrt((1 / n + n_te / n_tr) * v)
    return m, t, 2 * stats.t.sf(abs(t), n - 1)


def cmp(fsA, mA, fsB, mB, label):
    A = F[(F.featset == fsA) & (F.method == mA)].set_index(["rep", "fold"]).macro_f1
    B = F[(F.featset == fsB) & (F.method == mB)].set_index(["rep", "fold"]).macro_f1
    if A.empty or B.empty:
        return None
    dif = (A - B).dropna().to_numpy()
    m, t, p = nb_test(dif)
    bd = boots[(fsA, mA)] - boots[(fsB, mB)]
    pa = perf.set_index(["featset", "method"]).loc[(fsA, mA), "pooled_macro_f1"]
    pb = perf.set_index(["featset", "method"]).loc[(fsB, mB), "pooled_macro_f1"]
    return dict(comparison=label, A=f"{fsA}:{mA}", B=f"{fsB}:{mB}", pooled_diff=pa - pb,
                boot_ci_low=np.percentile(bd, 2.5), boot_ci_high=np.percentile(bd, 97.5),
                fold_mean_diff=m, cohen_dz=m / dif.std(ddof=1) if dif.std(ddof=1) > 0 else np.nan,
                nb_t=t, nb_p=p, n_pairs=len(dif))


C = []
for fs in ["ALL", "SENSOR_EMA", "EMA"]:
    C += [cmp(fs, "SoftVoting", fs, "SelectedSingle", f"[{fs}] Soft Voting vs selected single model"),
          cmp(fs, "HardVoting", fs, "SelectedSingle", f"[{fs}] Hard Voting vs selected single model"),
          cmp(fs, "HardVoting", fs, "SoftVoting", f"[{fs}] Hard vs Soft Voting (same members)")]
for me in ["SelectedSingle", "SoftVoting"]:
    C += [cmp("SENSOR_EMA", me, "EMA", me, f"Sensor contribution: SENSOR_EMA vs EMA ({me})"),
          cmp("ALL", me, "EMA", me, f"Sensor + demographic contribution: ALL vs EMA ({me})"),
          cmp("EMA", me, "HAPPY_ONLY", "SelectedSingle", f"EMA vs single-item 'happy' baseline ({me})"),
          cmp("SENSOR_DEMO", me, "SENSOR", me, f"Demographic/follow-up contribution: SENSOR_DEMO vs SENSOR ({me})"),
          # E6 (arousal outcome)
          cmp("SENSOR_IMPACTS", me, "IMPACTS", me, f"E6 sensor contribution: SENSOR_IMPACTS vs IMPACTS ({me})"),
          cmp("SENSOR", me, "IMPACTS", me, f"E6: SENSOR vs IMPACTS ({me})"),
          cmp("SENSOR_DEMO_NF", me, "SENSOR", me, f"E6 demographic contribution: SENSOR_DEMO_NF vs SENSOR ({me})")]
C = pd.DataFrame([c for c in C if c is not None])
if len(C):
    from statsmodels.stats.multitest import multipletests  # noqa
    ok = C.nb_p.notna()
    C.loc[ok, "p_holm"] = multipletests(C.loc[ok, "nb_p"], method="holm")[1]
C.round(4).to_csv(d / f"table_comparisons{sfx}.csv", index=False)

# ------------------------------------------------------------------ fold composition
comp.to_csv(d / "table_fold_composition.csv", index=False)

# ------------------------------------------------------------------ chance-level check
chance = []
for fs in ["SENSOR", "SENSOR_DEMO", "SENSOR_DEMO_NF", "IMPACTS", "SENSOR_IMPACTS"]:
    for me in ["SelectedSingle", "SoftVoting", "HardVoting"]:
        if (fs, me) in boots:
            lo, hi = np.percentile(boots[(fs, me)], 2.5), np.percentile(boots[(fs, me)], 97.5)
            chance.append(f"- {fs}:{me}: pooled Macro-F1 "
                          f"{perf.set_index(['featset', 'method']).loc[(fs, me), 'pooled_macro_f1']:.3f}, "
                          f"95% CI [{lo:.3f}, {hi:.3f}] (0.50 inside CI: {lo <= 0.5 <= hi})")


# ------------------------------------------------------------------ report
def md(df, cols):
    return df[cols].round(3).to_markdown(index=False)


key = perf[perf.method.isin(["SelectedSingle", "SoftVoting", "HardVoting"])]
rep = [f"# Analysis report: {d.name}",
       f"Scenario: **{cfg['scenario']}** | records {cfg['n_records']} | participants {cfg['n_users']} | "
       f"outcome {cfg.get('target', 'mood')} | class 0/1 {cfg['class_counts']} | repeats {cfg['repeats']} x "
       f"outer {cfg['outer_k']} | inner {cfg['inner_k']} | Optuna trials {cfg['trials']} | "
       f"threshold policy: {a.policy} | bootstrap B={a.B}",
       "", "## 1. Main table (selected single model and ensembles)",
       md(key, ["featset", "method", "pooled_macro_f1", "ci_low", "ci_high", "fold_mean", "fold_sd", "auc",
                "sensitivity", "specificity", "user_mean_accuracy", "user_weighted_macro_f1"]),
       "", "## 2. Comparisons (Nadeau-Bengio corrected t-test + Holm; CI: participant-level cluster bootstrap)",
       md(C, ["comparison", "pooled_diff", "boot_ci_low", "boot_ci_high", "cohen_dz", "nb_p", "p_holm"]) if len(C) else "-",
       "", "## 3. Chance-level check (sensor-based feature sets)", *chance,
       "", "## 4. Outer-fold composition (first repeat)",
       comp[comp.rep == 0].to_markdown(index=False),
       "", "## 5. All single models",
       md(perf, ["featset", "method", "pooled_macro_f1", "ci_low", "ci_high", "fold_mean", "fold_sd", "auc"])]
(d / f"report{sfx}.md").write_text("\n".join(rep), encoding="utf-8")
print("\n".join(rep[:12]))
print(f"\nWritten: {d}/report{sfx}.md, table_*{sfx}.csv")
