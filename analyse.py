"""Reproduce aggregate Case 2 results from a locally authorised Cut.csv."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
GROUPS = {
    "Grinding settings": slice(0, 8),
    "Air blade and knife pressures": slice(8, 14),
    "Disc-use counters": slice(14, 18),
    "Post-grind vacuum": slice(18, 19),
    "Water and feeding pressures": slice(19, 23),
}
COLORS = ["#127C7A", "#E09643", "#223755"]


def model_set():
    """Return fixed-capacity baselines and the nonlinear candidate."""
    return {
        "Prior": DummyClassifier(strategy="prior"),
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000)),
        "Forest": RandomForestClassifier(n_estimators=400, max_depth=6,
                                         min_samples_leaf=12, random_state=SEED, n_jobs=1),
    }


def metrics(y, score):
    """Summarize ranking and probability error on a shared evaluation set."""
    return dict(AP=average_precision_score(y, score), AUC=roc_auc_score(y, score),
                Brier=brier_score_loss(y, score))


def queue(y, score, share):
    """Evaluate an exact retrospective queue quota, breaking ties by file order."""
    n = int(np.ceil(share * len(y)))
    order = np.argsort(-score, kind="stable")
    tp = int(y.iloc[order[:n]].sum())
    return dict(reviewed=n, TP=tp, FP=n-tp, FN=int(y.sum())-tp,
                precision=tp/n, recall=tp/y.sum())


def permutation(model, x, y, groups):
    """Permute all columns of each group together to preserve within-group alignment."""
    rng = np.random.default_rng(SEED)
    base = average_precision_score(y, model.predict_proba(x)[:, 1])
    rows = []
    for label, columns in groups.items():
        drops = []
        for _ in range(20):
            xp = x.copy()
            xp.loc[:, columns] = x[columns].to_numpy()[rng.permutation(len(x))]
            drops.append(base - average_precision_score(y, model.predict_proba(xp)[:, 1]))
        rows.append(dict(factor=label, AP_drop=np.mean(drops), SD=np.std(drops, ddof=1)))
    return pd.DataFrame(rows).sort_values("AP_drop", ascending=False)


def bootstrap_delta(y, candidate, baseline):
    """Estimate descriptive paired uncertainty with a circular row-block bootstrap."""
    rng = np.random.default_rng(SEED)
    rows = []
    for block in (20, 40):
        delta = []
        for _ in range(600):
            begins = rng.integers(0, len(y), int(np.ceil(len(y)/block)))
            idx = ((begins[:, None] + np.arange(block)) % len(y)).ravel()[:len(y)]
            sample = y.iloc[idx]
            if sample.nunique() == 2:
                delta.append(average_precision_score(sample, candidate[idx])
                             - average_precision_score(sample, baseline[idx]))
        rows.append(dict(block=block, low=np.quantile(delta, .025),
                         high=np.quantile(delta, .975), replicates=len(delta)))
    return rows


def charts(out, splits, y, scores, grouped):
    """Save aggregate figures for the report and presentation."""
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 11, "axes.labelcolor": "#223755"})
    fig, ax = plt.subplots(figsize=(7.5, 3))
    vals = [item["rate"] * 100 for item in splits]
    bars = ax.bar([item["split"] for item in splits], vals, color=COLORS[0])
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set(ylim=(0, 85), ylabel="Positive label share (%)")
    fig.tight_layout()
    fig.savefig(out/"split_prevalence.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for key, color in zip(("Logistic", "Forest"), COLORS):
        p, r, _ = precision_recall_curve(y, scores[key])
        ax.plot(r, p, label=key, color=color, lw=2)
    ax.axhline(y.mean(), ls="--", color="#778397", label="Test prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.04))
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(out/"precision_recall.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.1))
    g = grouped.iloc[::-1]
    ax.barh(g.factor, g.AP_drop, color=COLORS[0])
    ax.axvline(0, color="#566579", lw=.8)
    ax.set_xlabel("Mean drop in test average precision")
    fig.tight_layout()
    fig.savefig(out/"factor_importance.png", dpi=190)
    plt.close(fig)


def main():
    """Audit, prepare, validate and evaluate models without exporting row-level data."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.csv)
    if raw.shape != (2798, 24) or raw.columns[0] != "Y" or set(raw.Y) != {0, 1}:
        raise ValueError("Expected the official 24-column binary Case 2 file.")
    if not np.isfinite(raw.to_numpy(dtype=float)).all():
        raise ValueError("Unexpected missing or non-finite values.")
    features = list(raw.columns[1:])
    clean = raw.drop_duplicates()
    if clean.duplicated(features).any():
        raise ValueError("Identical inputs carry conflicting labels.")
    # Split by original row positions, which survive exact deduplication.
    train, val, policy, test = [
        clean.loc[(clean.index >= start) & (clean.index < stop)]
        for start, stop in zip((0, 1399, 1958, 2238), (1399, 1958, 2238, len(raw)))
    ]
    constant = [c for c in features if train[c].nunique() == 1]
    columns = []
    aliases = {}
    for column in features:
        if column in constant:
            continue
        duplicate = next((c for c in columns if train[c].equals(train[column])), None)
        if duplicate:
            aliases[column] = duplicate
        else:
            columns.append(column)
    groups = {k: [c for c in features[v] if c in columns] for k, v in GROUPS.items()}
    sets = list(zip(("Train", "Validation", "Policy", "Test"), (train, val, policy, test)))
    splits = [dict(split=k, n=len(d), positives=int(d.Y.sum()), rate=d.Y.mean()) for k,d in sets]
    fit = pd.concat([train, val])
    rows, scores = [], {}
    for name, model in model_set().items():
        model.fit(train[columns], train.Y)
        rows.append(dict(model=name, split="Validation",
                         **metrics(val.Y, model.predict_proba(val[columns])[:,1])))
        model.fit(fit[columns], fit.Y)
        scores[name] = model.predict_proba(test[columns])[:,1]
        rows.append(dict(model=name, split="Test", **metrics(test.Y, scores[name])))
    result = pd.DataFrame(rows)
    selected = result.query("split == 'Validation'").sort_values("AP", ascending=False).iloc[0].model
    model = model_set()[selected].fit(fit[columns], fit.Y)
    grouped = permutation(model, test[columns], test.Y, groups)
    individual = permutation(model, test[columns], test.Y, {c:[c] for c in columns})
    counter_free = [c for c in columns if c not in groups["Disc-use counters"]]
    robust = model_set()[selected].fit(fit[counter_free], fit.Y)
    drop_scores = robust.predict_proba(test[counter_free])[:,1]
    policy_scores = model.predict_proba(policy[columns])[:,1]
    threshold = float(np.sort(policy_scores)[-int(np.ceil(.2*len(policy)))])
    alerts = scores[selected] >= threshold
    tp = int(test.Y[alerts].sum())
    threshold_test = dict(threshold=threshold, calibration_fraction=float((policy_scores>=threshold).mean()),
                          alerts=int(alerts.sum()), TP=tp, FP=int(alerts.sum())-tp,
                          FN=int(test.Y.sum())-tp)
    # Flag extreme tails with training-only Tukey outer fences; retain plausible rare settings.
    q1,q3 = train[columns].quantile(.25),train[columns].quantile(.75)
    iqr = q3-q1
    continuous = iqr[(iqr>0) & (train[columns].nunique()>=15)].index
    tail = ((clean[continuous]<q1[continuous]-3*iqr[continuous]) |
            (clean[continuous]>q3[continuous]+3*iqr[continuous]))
    stats = dict(rows=len(raw), positives=int(raw.Y.sum()), unique_rows=len(clean),
                 unique_positives=int(clean.Y.sum()), constant=constant, aliases=aliases,
                 alias_global_check={k:bool(clean[k].equals(clean[v])) for k,v in aliases.items()},
                 predictors=len(columns), splits=splits, selected=selected,
                 tail_rows=int(tail.any(axis=1).sum()), tail_fields=len(continuous),
                 outside_fit_range=int(((test[columns]<fit[columns].min()) |
                                         (test[columns]>fit[columns].max())).any(axis=1).sum()),
                 queue={k:{str(s):queue(test.Y,v,s) for s in (.1,.2,.3)} for k,v in scores.items()},
                 threshold_test=threshold_test, without_counters=metrics(test.Y,drop_scores),
                 bootstrap=bootstrap_delta(test.Y,scores["Forest"],scores["Logistic"]),
                 sha256=sha256(args.csv.read_bytes()).hexdigest(),
                 versions=dict(python=platform.python_version(), pandas=pd.__version__,
                               numpy=np.__version__, sklearn=sklearn.__version__,
                               matplotlib=matplotlib.__version__))
    result.to_csv(args.out/"metrics.csv",index=False)
    grouped.to_csv(args.out/"group_importance.csv",index=False)
    individual.to_csv(args.out/"individual_importance.csv",index=False)
    (args.out/"audit.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    charts(args.out,splits,test.Y,scores,grouped)


if __name__ == "__main__":
    main()
