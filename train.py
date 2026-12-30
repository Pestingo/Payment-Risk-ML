"""Reproducible offline experiment for synthetic risk ranking."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/payment-risk-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, precision_score, recall_score, f1_score,
                             brier_score_loss)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from synthetic_data import (generate_events, temporal_split, FEATURES, TARGET,
                            NUMERIC_FEATURES, CATEGORICAL_FEATURES)

SEED = 2027
FN_COST, FP_COST = 5, 1  # Illustrative units, not ZAR or actual bank costs.
MODEL_NAMES = ["prior_baseline", "logistic_regression", "random_forest"]
DISPLAY_NAMES = {"prior_baseline": "Prior baseline", "logistic_regression": "Logistic regression",
                 "random_forest": "Random forest"}


def build_models(seed: int = SEED) -> dict:
    def preprocess():
        return ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ])
    return {
        "prior_baseline": Pipeline([("features", preprocess()), ("classifier", DummyClassifier(strategy="prior"))]),
        "logistic_regression": Pipeline([("features", preprocess()),
                                           ("classifier", LogisticRegression(max_iter=1000, random_state=seed))]),
        "random_forest": Pipeline([("features", preprocess()),
                                     ("classifier", RandomForestClassifier(n_estimators=140, min_samples_leaf=18,
                                         max_depth=9, random_state=seed, n_jobs=2))]),
    }


def probability_metrics(y, score) -> dict:
    return {"average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "brier_score": float(brier_score_loss(y, score)),
            "prevalence": float(np.mean(y))}


def threshold_metrics(y, score, threshold: float) -> dict:
    pred = np.asarray(score) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    return {"threshold": float(threshold), "true_negative": tn, "false_positive": fp,
            "false_negative": fn, "true_positive": tp,
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "alert_rate": float(np.mean(pred)),
            "illustrative_cost_per_1000": float(1000 * (FN_COST * fn + FP_COST * fp) / len(y))}


def select_threshold(y, score) -> tuple[float, pd.DataFrame]:
    """Choose threshold by minimum validation cost; ties choose higher threshold."""
    thresholds = np.r_[np.linspace(0, 1, 201), np.nextafter(1., np.inf)]
    table = pd.DataFrame([threshold_metrics(y, score, t) for t in thresholds])
    chosen = table.sort_values(["illustrative_cost_per_1000", "threshold"],
                               ascending=[True, False]).iloc[0]
    return float(chosen["threshold"]), table


def run_experiment(n: int = 18_000, seed: int = SEED) -> tuple[dict, dict]:
    data = generate_events(n, seed)
    splits = temporal_split(data)
    train, validation, test = (splits[k] for k in ("train", "validation", "test"))
    models = build_models(seed)
    val_scores, val_summary = {}, {}
    for name, model in models.items():
        model.fit(train[FEATURES], train[TARGET])
        score = model.predict_proba(validation[FEATURES])[:, 1]
        val_scores[name] = score
        val_summary[name] = probability_metrics(validation[TARGET], score)
    # Choose by validation AP alone, before inspecting test model performance.
    selected = max(("logistic_regression", "random_forest"),
                   key=lambda k: val_summary[k]["average_precision"])
    threshold, threshold_table = select_threshold(validation[TARGET], val_scores[selected])
    test_scores = {k: model.predict_proba(test[FEATURES])[:, 1] for k, model in models.items()}
    holdout = {k: probability_metrics(test[TARGET], s) for k, s in test_scores.items()}
    chosen_test = threshold_metrics(test[TARGET], test_scores[selected], threshold)
    default_test = threshold_metrics(test[TARGET], test_scores[selected], .5)
    # All-hypothetical "never flag"/"flag all" comparisons.
    summary = {"dataset": {"seed": seed, "rows": n, "synthetic": True, "features": FEATURES},
               "split": {k: {"rows": len(d), "positive_count": int(d[TARGET].sum()),
                             "prevalence": float(d[TARGET].mean()),
                             "start": d.event_time_utc.min().isoformat(),
                             "end": d.event_time_utc.max().isoformat()} for k,d in splits.items()},
               "selection": {"metric": "validation_average_precision", "model": selected,
                             "validation_threshold_cost_weights": {"false_negative": FN_COST, "false_positive": FP_COST},
                             "threshold": threshold},
               "validation": val_summary, "holdout": holdout,
               "selected_holdout_threshold": chosen_test,
               "selected_holdout_default_0_5": default_test,
               "holdout_never_flag": threshold_metrics(test[TARGET], np.zeros(len(test)), .5),
               "holdout_flag_all": threshold_metrics(test[TARGET], np.ones(len(test)), .5)}
    evidence = {"splits": splits, "test_scores": test_scores, "threshold_table": threshold_table}
    return summary, evidence


def save_reports(summary: dict, evidence: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    table = evidence["threshold_table"]
    table.to_csv(output / "validation_thresholds.csv", index=False)
    test = evidence["splits"]["test"]
    chosen = summary["selection"]["model"]
    metric = summary["selected_holdout_threshold"]
    colors = {"prior_baseline": "#8c9ca8", "logistic_regression": "#18a999", "random_forest": "#ef946c"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#34495e",
                         "xtick.color": "#34495e", "ytick.color": "#34495e"})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), facecolor="#f5f7fa")
    fig.subplots_adjust(left=.06, right=.97, top=.79, bottom=.18, wspace=.38)
    fig.text(.06, .94, "Payment risk | Model evaluation", fontsize=23, fontweight="bold", color="#17324d")
    fig.text(.06, .877, "SYNTHETIC EVENTS  /  CHRONOLOGICAL HOLDOUT  /  EXPERIMENT 2027", fontsize=10,
             color="#526779", fontweight="bold")
    ax = axes[0]
    for name, score in evidence["test_scores"].items():
        p,r,_ = precision_recall_curve(test[TARGET], score)
        ap = summary["holdout"][name]["average_precision"]
        if name == "prior_baseline":
            ax.axhline(ap, color=colors[name], linestyle="--", label=f"Prior  AP={ap:.3f}")
        else:
            ax.plot(r,p,color=colors[name],lw=2,label=f"{DISPLAY_NAMES[name]}  AP={ap:.3f}")
    ax.set(xlabel="Recall", ylabel="Precision", ylim=(0,1.02),xlim=(0,1))
    ax.set_title("01   Holdout precision-recall", loc="left", fontweight="bold", color="#17324d")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.grid(alpha=.15)
    ax=axes[1]
    ax.plot(table.threshold, table.illustrative_cost_per_1000, color="#18a999", lw=2.4)
    ax.axvline(metric["threshold"], color="#ef946c", ls="--", label=f"Chosen: {metric['threshold']:.3f}")
    ax.set(xlim=(0,1), xlabel="Review threshold", ylabel="Cost per 1,000 simulated events")
    ax.set_title("02   Validation threshold",loc="left",fontweight="bold",color="#17324d")
    ax.legend(frameon=False,fontsize=9)
    ax.grid(alpha=.15)
    ax=axes[2]
    cm=np.array([[metric["true_negative"],metric["false_positive"]],
                 [metric["false_negative"],metric["true_positive"]]])
    norm=cm/cm.sum(axis=1, keepdims=True)
    ax.imshow(norm,cmap="GnBu",vmin=0,vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{cm[i,j]:,}\n{norm[i,j]:.0%}",ha="center",va="center",
                    fontsize=13,color="white" if norm[i,j]>.67 else "#17324d",fontweight="bold")
    ax.set(xticks=[0,1],xticklabels=["No flag","Flag"],yticks=[0,1],
           yticklabels=["Non-fraud","Fraud"],xlabel="Simulated review decision",ylabel="Simulated label")
    ax.set_title("03   Holdout confusion matrix",loc="left",fontweight="bold",color="#17324d")
    fig.text(.06,.07,f"Selected: {DISPLAY_NAMES[chosen]}  •  Holdout AP {summary['holdout'][chosen]['average_precision']:.3f}  •  Recall {metric['recall']:.1%}  •  Alert rate {metric['alert_rate']:.1%}",
             fontsize=11,color="#17324d",fontweight="bold")
    fig.text(.06,.025,"Illustrative research only. No real bank data, financial decisions or validated production performance.",fontsize=9,color="#526779")
    fig.savefig(output/"evaluation_dashboard.png",dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(fig)
    # A second plot makes out-of-time shift and label imbalance explicit.
    fig, ax=plt.subplots(figsize=(9,4.6),facecolor="#f5f7fa")
    fig.subplots_adjust(left=.11,right=.97,top=.75,bottom=.18)
    fig.text(.11,.91,"Data split | Label prevalence",fontweight="bold",fontsize=20,color="#17324d")
    fig.text(.11,.84,"All values generated from a fictional payment-event simulation.",fontsize=10,color="#526779")
    keys=list(summary["split"])
    vals=[summary["split"][k]["prevalence"]*100 for k in keys]
    bars=ax.bar([k.capitalize() for k in keys],vals,color=["#17324d","#18a999","#ef946c"],width=.55)
    for b,k,v in zip(bars,keys,vals):
        d=summary["split"][k]
        ax.text(b.get_x()+b.get_width()/2,v+.18,f"{v:.1f}%\n{d['positive_count']:,} / {d['rows']:,}",ha="center",fontweight="bold",color="#17324d")
    ax.set(ylim=(0,max(vals)*1.36),ylabel="Simulated positive labels (%)")
    ax.grid(axis="y",alpha=.18)
    fig.text(.11,.04,"Train: Jan–Apr   /   Validation: May   /   Test: Jun 2026",fontsize=10,color="#526779")
    fig.savefig(output/"split_prevalence.png",dpi=160,bbox_inches="tight",facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows",type=int,default=18_000)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--output",type=Path,default=Path("reports"))
    args=parser.parse_args()
    summary,evidence=run_experiment(args.rows,args.seed)
    save_reports(summary,evidence,args.output)
    print(json.dumps({"selected":summary["selection"], "holdout":summary["holdout"],
                      "threshold_metrics":summary["selected_holdout_threshold"]},indent=2))


if __name__ == "__main__":
    main()
