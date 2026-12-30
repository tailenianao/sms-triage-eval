#!/usr/bin/env python3
"""Run the full reproducible classical benchmark and generate figures and metrics.

Selection discipline:
1. Representation (word / char / word_char) and smoothing (alpha) are chosen by
   5-fold cross-validation on TRAIN ONLY, subject to a short-message ham safety check.
2. The deployed threshold is fixed a priori by the asymmetric cost model (5:1 -> 5/6).
   Validation-optimal thresholds are reported for transparency, never tuned on test.
3. Synthetic local probes are evaluated once at the end and NEVER used for fitting.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from download_data import download_and_extract  # noqa: E402
from triage.data import (  # noqa: E402
    deduplicate_messages,
    load_local_probes,
    load_uci_sms,
    mask_pii,
    normalize_for_dedup,
    stratified_split,
)
from triage.evaluate import (  # noqa: E402
    bayes_cost_threshold,
    bootstrap_metric_ci,
    classification_report_dict,
    length_slice_report,
    predict_at_threshold,
    select_threshold,
    sweep_thresholds,
)
from triage.models import (  # noqa: E402
    GDLogisticClassifier,
    KeywordSpamBaseline,
    MajorityClassBaseline,
    build_nb_pipeline,
    explain_message,
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
    }
)

BLUE = "#2B6CB0"
GREEN = "#2F855A"
AMBER = "#D69E2E"
RED = "#C53030"
GREY = "#718096"


def cross_validate_nb_config(train_df: pd.DataFrame, kind: str, alpha: float, seed: int = 42):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    y_all = train_df["label"].to_numpy()
    lengths = train_df["text"].str.len().to_numpy()
    scores = []
    oof_pred = np.zeros_like(y_all)
    for tr_idx, va_idx in skf.split(train_df["text"], y_all):
        pipe = build_nb_pipeline(kind=kind, alpha=alpha)
        pipe.fit(train_df["text"].iloc[tr_idx], y_all[tr_idx])
        p_val = pipe.predict_proba(train_df["text"].iloc[va_idx])[:, 1]
        pred = predict_at_threshold(p_val, bayes_cost_threshold())
        oof_pred[va_idx] = pred
        scores.append(classification_report_dict(y_all[va_idx], pred)["macro_f1"])
    m = classification_report_dict(y_all, oof_pred)
    short_mask = lengths <= 40
    short_ham = short_mask & (y_all == 0)
    short_ham_fp = int(((oof_pred == 1) & short_ham).sum())
    short_ham_rate = short_ham_fp / max(1, int(short_ham.sum()))
    return {
        "kind": kind,
        "alpha": alpha,
        "cv_macro_f1_mean": float(np.mean(scores)),
        "cv_macro_f1_std": float(np.std(scores)),
        "oof_macro_f1": m["macro_f1"],
        "oof_ham_misfiled_rate": m["ham_misfiled_rate"],
        "short_ham_n": int(short_ham.sum()),
        "short_ham_fp": short_ham_fp,
        "short_ham_misfile_rate": short_ham_rate,
    }


def run_all(data_path: Path | None = None, skip_download: bool = False) -> dict:
    t0 = time.time()
    figures_dir = ROOT / "figures"
    results_dir = ROOT / "results"
    artifacts_dir = ROOT / "artifacts"
    for d in (figures_dir, results_dir, artifacts_dir):
        d.mkdir(parents=True, exist_ok=True)

    raw_file = data_path or (ROOT / "data" / "raw" / "SMSSpamCollection")
    if not raw_file.exists():
        if skip_download:
            raise FileNotFoundError(f"Raw file missing and --skip-download set: {raw_file}")
        download_and_extract(raw_file.parent)

    manifest = json.loads((raw_file.parent / "download_manifest.json").read_text(encoding="utf-8"))
    raw_df = load_uci_sms(raw_file)
    dedup_df, dedup_stats = deduplicate_messages(raw_df)
    train_df, val_df, test_df = stratified_split(dedup_df, seed=42)

    # Guard against near-duplicate leakage across splits.
    train_keys = set(train_df["text"].map(normalize_for_dedup))
    val_keys = set(val_df["text"].map(normalize_for_dedup))
    test_keys = set(test_df["text"].map(normalize_for_dedup))
    assert not (train_keys & val_keys) and not (train_keys & test_keys) and not (val_keys & test_keys)

    # --- 1. Representation x smoothing grid on TRAIN CV ---
    alphas = [0.01, 0.03, 0.1, 0.3, 1.0]
    kinds = ["word", "char", "word_char"]
    cv_rows = [cross_validate_nb_config(train_df, k, a) for k in kinds for a in alphas]
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(results_dir / "cv_grid.csv", index=False)

    safety_ceiling = 0.08
    eligible = cv_df[cv_df["short_ham_misfile_rate"] <= safety_ceiling]
    assert not eligible.empty, "No configuration satisfied the short-ham safety ceiling"
    eligible = eligible.sort_values(
        ["cv_macro_f1_mean", "oof_ham_misfiled_rate", "short_ham_misfile_rate", "alpha"],
        ascending=[False, True, True, True],
    )
    best_cfg = eligible.iloc[0]
    best_kind, best_alpha = str(best_cfg["kind"]), float(best_cfg["alpha"])

    # Repeated 5-fold CV for the selected configuration.
    repeated_scores = []
    for repeat in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + repeat)
        y_tr = train_df["label"].to_numpy()
        for tr_idx, va_idx in skf.split(train_df["text"], y_tr):
            pipe = build_nb_pipeline(best_kind, best_alpha)
            pipe.fit(train_df["text"].iloc[tr_idx], y_tr[tr_idx])
            pred = pipe.predict(train_df["text"].iloc[va_idx])
            repeated_scores.append(
                classification_report_dict(y_tr[va_idx], pred)["macro_f1"]
            )

    nb_pipe = build_nb_pipeline(best_kind, best_alpha)
    nb_pipe.fit(train_df["text"], train_df["label"])
    val_p = nb_pipe.predict_proba(val_df["text"])[:, 1]
    test_p = nb_pipe.predict_proba(test_df["text"])[:, 1]

    # --- 2. Baselines and full-batch GD logistic comparator ---
    majority = MajorityClassBaseline().fit(train_df["label"])
    keyword = KeywordSpamBaseline()
    y_val, y_test = val_df["label"].to_numpy(), test_df["label"].to_numpy()

    baseline_results = {
        "majority": classification_report_dict(y_test, majority.predict(test_df["text"])),
        "keyword_rules": classification_report_dict(y_test, keyword.predict(test_df["text"])),
    }

    vec_nb = nb_pipe.named_steps["features"]
    X_train_vec = vec_nb.transform(train_df["text"])
    X_val_vec = vec_nb.transform(val_df["text"])
    X_test_vec = vec_nb.transform(test_df["text"])

    lr_rows = []
    lr_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    for lr in lr_grid:
        model = GDLogisticClassifier(lr=lr, epochs=250).fit(X_train_vec, train_df["label"].to_numpy(), X_val_vec, y_val)
        p_val_gd = model.predict_proba(X_val_vec)[:, 1]
        pred_val = predict_at_threshold(p_val_gd, 0.5)
        m_val = classification_report_dict(y_val, pred_val)
        pred_test = predict_at_threshold(model.predict_proba(X_test_vec)[:, 1], 0.5)
        m_test = classification_report_dict(y_test, pred_test)
        lr_rows.append(
            {
                "lr": lr,
                "epochs_run": len(model.history["train_loss"]),
                "diverged": model.diverged,
                "final_train_loss": model.history["train_loss"][-1],
                "final_val_loss": model.history["val_loss"][-1] if model.history["val_loss"] else None,
                "val_cost_at_0_5": m_val["expected_cost"],
                "val_macro_f1_at_0_5": m_val["macro_f1"],
                "test_macro_f1_at_0_5": m_test["macro_f1"],
                "test_spam_recall_at_0_5": m_test["spam_recall"],
            }
        )
    lr_df = pd.DataFrame(lr_rows)
    lr_df.to_csv(results_dir / "gd_logistic_lr.csv", index=False)
    best_lr_row = lr_df.sort_values(["val_cost_at_0_5", "val_macro_f1_at_0_5", "lr"], ascending=[True, False, True]).iloc[0]
    best_lr = float(best_lr_row["lr"])
    gd_model = GDLogisticClassifier(lr=best_lr, epochs=250).fit(
        X_train_vec, train_df["label"].to_numpy(), X_val_vec, y_val
    )
    gd_test_p = gd_model.predict_proba(X_test_vec)[:, 1]
    baseline_results["gd_logistic_at_0_5"] = classification_report_dict(y_test, predict_at_threshold(gd_test_p, 0.5))

    # --- 3. Threshold sweep on VALIDATION ---
    val_sweep = sweep_thresholds(y_val, val_p)
    val_sweep.to_csv(results_dir / "validation_threshold_sweep.csv", index=False)
    bayes_t = bayes_cost_threshold(5.0, 1.0)
    t_min_cost = select_threshold(val_sweep, "min_cost")
    t_max_f1 = select_threshold(val_sweep, "max_macro_f1")

    threshold_comparison = {}
    for name, t in [
        ("default_0_5", 0.5),
        ("bayes_cost_5_6", bayes_t),
        ("validation_min_cost", t_min_cost),
        ("validation_max_macro_f1", t_max_f1),
    ]:
        threshold_comparison[name] = {
            "threshold": t,
            "validation": classification_report_dict(y_val, predict_at_threshold(val_p, t)),
            "test": classification_report_dict(y_test, predict_at_threshold(test_p, t)),
        }

    test_metrics = threshold_comparison["bayes_cost_5_6"]["test"]
    test_pred_5_6 = predict_at_threshold(test_p, bayes_t)
    test_macro_ci = bootstrap_metric_ci(y_test, test_pred_5_6, "macro_f1", n_boot=1000, seed=42)

    # --- 4. Local synthetic probes (evaluation only, never tuned on) ---
    probe_groups, probe_meta = load_local_probes(ROOT / "data" / "probes_synthetic.json")
    # Verify probe labels counts match declared metadata.
    all_probes = probe_groups["all_local_probes"]
    n_ham_probes = int((all_probes["label"] == 0).sum())
    n_spam_probes = int((all_probes["label"] == 1).sum())
    assert len(all_probes) == probe_meta["counts"]["total"]
    assert n_ham_probes == probe_meta["counts"]["ham_total"]
    assert n_spam_probes == probe_meta["counts"]["spam_total"]

    overlap_count = len(set(all_probes["text"].map(normalize_for_dedup)) & set(dedup_df["text"].map(normalize_for_dedup)))

    probes_eval = {}
    for name, df in probe_groups.items():
        p = nb_pipe.predict_proba(df["text"])[:, 1]
        probes_eval[name] = {
            "at_0_5": classification_report_dict(df["label"], predict_at_threshold(p, 0.5)),
            "at_5_6": classification_report_dict(df["label"], predict_at_threshold(p, bayes_t)),
            "gd_logistic_at_0_5": classification_report_dict(
                df["label"], predict_at_threshold(gd_model.predict_proba(vec_nb.transform(df["text"]))[:, 1], 0.5)
            ),
        }

    # False-negative examples on local probes (top missed local spam with highest P(spam)).
    local_spam_mask = (all_probes["label"] == 1).to_numpy()
    local_p_spam = nb_pipe.predict_proba(all_probes["text"])[:, 1]
    missed_local = all_probes.loc[local_spam_mask & (local_p_spam < bayes_t)].copy()
    missed_local["p_spam"] = local_p_spam[local_spam_mask & (local_p_spam < bayes_t)]
    missed_local = missed_local.sort_values("p_spam", ascending=False).head(8)
    missed_local_examples = [
        {"id": row.id, "p_spam": round(float(row.p_spam), 4), "text": mask_pii(row.text)}
        for row in missed_local.itertuples()
    ]

    fn_test_df = test_df.loc[(test_pred_5_6 == 0) & (y_test == 1)].copy()
    fn_test_df["p_spam"] = test_p[(test_pred_5_6 == 0) & (y_test == 1)]
    fn_test_df = fn_test_df.sort_values("p_spam", ascending=False)
    test_fn_examples = [
        {"p_spam": round(float(r.p_spam), 4), "text": mask_pii(r.text)} for r in fn_test_df.head(6).itertuples()
    ]

    length_slices_test = length_slice_report(test_df["text"], y_test, test_pred_5_6)

    # Explainability examples (masked numbers).
    explain_examples = []
    for label_desc, txt in [
        ("Classic UCI promotional spam", "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)"),
        ("Malay loan scam with large numeric token", "Pinjaman segera diluluskan! RM5,000 masuk akaun dalam 15 minit tanpa cagaran."),
        ("Malay phishing scam without round-number cue", "Bank Negara Malaysia notice: Akaun anda dibekukan kerana transaksi mencurigakan. Sahkan di mybank-sahkan.net"),
    ]:
        info = explain_message(nb_pipe, txt, top_k=5)
        state = "flagged spam" if info["p_spam"] >= bayes_t else "missed (kept as ham)"
        info["description"] = f"{label_desc} — {state} at threshold 5/6"
        info["text"] = txt
        explain_examples.append(info)

    # --- 5. Save fitted pipeline artifact for app.py ---
    artifact = {
        "pipeline": nb_pipe,
        "threshold": bayes_t,
        "cost_fp": 5.0,
        "cost_fn": 1.0,
        "kind": best_kind,
        "alpha": best_alpha,
    }
    joblib.dump(artifact, artifacts_dir / "triage_nb.joblib", compress=3)
    artifact_size_mb = round((artifacts_dir / "triage_nb.joblib").stat().st_size / (1024 * 1024), 2)

    metrics = {
        "config": {
            "seed": 42,
            "best_kind": best_kind,
            "best_alpha": best_alpha,
            "cv_macro_f1_mean": float(best_cfg["cv_macro_f1_mean"]),
            "cv_short_ham_misfile_rate": float(best_cfg["short_ham_misfile_rate"]),
            "cv_safety_ceiling_short_ham": safety_ceiling,
            "repeated_5fold_cv_macro_f1_mean": float(np.mean(repeated_scores)),
            "repeated_5fold_cv_macro_f1_std": float(np.std(repeated_scores)),
            "deployed_threshold": bayes_t,
            "cost_fp": 5.0,
            "cost_fn": 1.0,
            "bayes_threshold_derivation": "C_FP / (C_FP + C_FN) = 5 / (5 + 1) = 5/6",
        },
        "dataset": {
            **dedup_stats,
            "raw_spam_share": raw_df["label"].mean(),
            "dedup_spam_share": dedup_stats["spam"] / dedup_stats["deduplicated_rows"],
            "splits": {
                "train": {"n": int(len(train_df)), "ham": int((train_df["label"] == 0).sum()), "spam": int((train_df["label"] == 1).sum())},
                "val": {"n": int(len(val_df)), "ham": int((val_df["label"] == 0).sum()), "spam": int((val_df["label"] == 1).sum())},
                "test": {"n": int(len(test_df)), "ham": int((test_df["label"] == 0).sum()), "spam": int((test_df["label"] == 1).sum())},
            },
            "source_doi": manifest["doi"],
            "source_license": manifest["license"],
        },
        "baselines_test": baseline_results,
        "nb_test": test_metrics,
        "nb_test_macro_f1_bootstrap_95ci": test_macro_ci,
        "gd_logistic_best_lr_by_val_cost": best_lr,
        "gd_logistic_test_at_0_5": baseline_results["gd_logistic_at_0_5"],
        "gd_logistic_note": "Sigmoid + mean BCE is full-batch logistic regression, not a step-function perceptron.",
        "threshold_comparison": threshold_comparison,
        "validation_optimal_thresholds": {
            "min_cost_threshold": t_min_cost,
            "min_cost_value": float(val_sweep["expected_cost"].min()),
            "max_macro_f1_threshold": t_max_f1,
            "max_macro_f1_value": float(val_sweep["macro_f1"].max()),
        },
        "local_probes": {
            "metadata": probe_meta,
            "overlap_with_uci_normalized": overlap_count,
            "results": probes_eval,
            "missed_local_spam_examples": missed_local_examples,
            "gd_logistic_all_probes_at_0_5": classification_report_dict(
                all_probes["label"],
                predict_at_threshold(gd_model.predict_proba(vec_nb.transform(all_probes["text"]))[:, 1], 0.5),
            ),
        },
        "test_false_negatives_examples": test_fn_examples,
        "test_false_positives_count": test_metrics["fp"],
        "test_false_negatives_count": test_metrics["fn"],
        "length_slices_test": length_slices_test,
        "explainability_examples": explain_examples,
        "runtime_seconds": round(time.time() - t0, 2),
        "artifact_size_mb": artifact_size_mb,
        "not_run_in_build_environment": [
            "scripts/run_embedding_baseline.py (requires downloading a pretrained transformer from Hugging Face)",
            "Live LLM API inference in scripts/run_llm_baseline.py (requires user-supplied API credentials)",
        ],
    }

    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    make_figures(cv_df, val_sweep, bayes_t, metrics, figures_dir)

    assert test_metrics["macro_f1"] > 0.85, f"Unexpectedly low test macro-F1: {test_metrics['macro_f1']}"
    print(json.dumps({
        "best_kind": best_kind,
        "best_alpha": best_alpha,
        "test_macro_f1": test_metrics["macro_f1"],
        "test_spam_recall": test_metrics["spam_recall"],
        "test_fp": test_metrics["fp"],
        "test_fn": test_metrics["fn"],
        "local_all_macro_f1_5_6": probes_eval["all_local_probes"]["at_5_6"]["macro_f1"],
        "local_all_spam_recall_5_6": probes_eval["all_local_probes"]["at_5_6"]["spam_recall"],
        "local_all_ham_fp_5_6": probes_eval["all_local_probes"]["at_5_6"]["fp"],
        "runtime_seconds": metrics["runtime_seconds"],
        "artifact_size_mb": artifact_size_mb,
    }, indent=2))
    return metrics


def make_figures(cv_df: pd.DataFrame, val_sweep: pd.DataFrame, bayes_t: float, m: dict, out_dir: Path) -> None:
    # Figure 1: model family comparison on UCI held-out test.
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ["Majority class", "Keyword rules", "Logistic (GD, 0.5)", f"Naive Bayes ({bayes_t:.3f})"]
    entries = [
        m["baselines_test"]["majority"],
        m["baselines_test"]["keyword_rules"],
        m["baselines_test"]["gd_logistic_at_0_5"],
        m["nb_test"],
    ]
    x = np.arange(len(names))
    w = 0.34
    mf1 = [e["macro_f1"] for e in entries]
    srec = [e["spam_recall"] for e in entries]
    b1 = ax.bar(x - w / 2, mf1, w, label="Macro-F1", color=BLUE)
    b2 = ax.bar(x + w / 2, srec, w, label="Spam recall", color=GREEN)
    ax.bar_label(b1, fmt="%.3f", fontsize=9, padding=3)
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=3)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score (0 to 1)")
    maj_acc_pct = m["baselines_test"]["majority"]["accuracy"] * 100
    ax.set_title(f"Held-out UCI test: {maj_acc_pct:.1f}% majority-class accuracy is a trap", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig1_baselines_and_models.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: validation operating-point trade-off.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot(val_sweep["threshold"], val_sweep["macro_f1"], color=BLUE, label="Macro-F1")
    ax.plot(val_sweep["threshold"], val_sweep["spam_recall"], color=GREEN, label="Spam recall")
    ax.plot(val_sweep["threshold"], val_sweep["ham_misfiled_rate"], color=RED, label="Ham misfiled rate")
    ax.axvline(0.5, color=GREY, linestyle="--", linewidth=1.2, label="Default 0.5")
    ax.axvline(bayes_t, color=AMBER, linestyle="-", linewidth=2, label="Cost model 5/6 (0.833)")
    ax.set_xlabel("Decision threshold on P(spam)")
    ax.set_ylabel("Rate / score")
    ax.set_title("Validation: recall and ham safety trade off")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(linestyle=":", alpha=0.4)

    ax2 = axes[1]
    ax2.plot(val_sweep["threshold"], val_sweep["expected_cost"], color=RED, label="Expected cost (5*FP + 1*FN)")
    ax2.axvline(0.5, color=GREY, linestyle="--", linewidth=1.2, label="Default 0.5")
    ax2.axvline(bayes_t, color=AMBER, linestyle="-", linewidth=2, label="Model-implied 5/6")
    best_val_row = val_sweep.loc[val_sweep["expected_cost"].idxmin()]
    ax2.scatter([best_val_row["threshold"]], [best_val_row["expected_cost"]], color=RED, zorder=5)
    ax2.annotate(
        f"Val min cost = {best_val_row['expected_cost']:.0f} at t={best_val_row['threshold']:.2f}",
        xy=(best_val_row["threshold"], best_val_row["expected_cost"]),
        xytext=(0.45, 3.0),
        arrowprops=dict(arrowstyle="->", color=GREY),
        fontsize=9,
    )
    ax2.set_xlabel("Decision threshold on P(spam)")
    ax2.set_ylim(0, float(val_sweep["expected_cost"].max()) * 1.12)
    ax2.set_ylabel("Validation weighted error cost")
    ax2.set_title("Asymmetric cost landscape on validation")
    ax2.legend(fontsize=8, frameon=False)
    ax2.grid(linestyle=":", alpha=0.4)
    fig.suptitle("Choosing the operating point on validation only (never on test)", y=1.02, fontsize=12)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig2_threshold_tradeoff.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: CV representation x alpha heatmap.
    alphas = sorted(cv_df["alpha"].unique())
    kinds = ["word", "char", "word_char"]
    pivot_f1 = cv_df.pivot(index="kind", columns="alpha", values="cv_macro_f1_mean").loc[kinds, alphas]
    pivot_sh = cv_df.pivot(index="kind", columns="alpha", values="short_ham_misfile_rate").loc[kinds, alphas]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, pivot, title, fmt, cmap in [
        (axes[0], pivot_f1, "5-fold CV macro-F1 (train only)", "{:.4f}", "Blues"),
        (axes[1], pivot_sh, "CV short-ham misfile rate (<=40 chars)", "{:.3f}", "Oranges"),
    ]:
        ax.pcolormesh(pivot.values, cmap=cmap, edgecolors="white", linewidth=1.5)
        ax.set_xticks(np.arange(len(alphas)) + 0.5, [str(a) for a in alphas])
        ax.set_yticks(np.arange(len(kinds)) + 0.5, kinds)
        ax.invert_yaxis()
        ax.set_xlabel("Laplace smoothing alpha")
        ax.set_title(title)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val_ij = pivot.values[i, j]
                vmin, vmax = pivot.values.min(), pivot.values.max()
                txt_color = "white" if (val_ij - vmin) / max(1e-12, (vmax - vmin)) > 0.55 else "black"
                ax.text(j + 0.5, i + 0.5, fmt.format(val_ij), ha="center", va="center", fontsize=9, color=txt_color, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig3_cv_representation_smoothing.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: domain gap across UCI test and synthetic local probe groups.
    groups_order = ["UCI held-out test", "Local: Malaysian context", "Local: F&B owner orders", "Local: short & adversarial"]
    keys = ["UCI", "malaysian_context", "owner_orders", "short_adversarial"]
    mf1_vals, rec_vals = [], []
    for k in keys:
        if k == "UCI":
            mm = m["nb_test"]
        else:
            mm = m["local_probes"]["results"][k]["at_5_6"]
        mf1_vals.append(mm["macro_f1"])
        rec_vals.append(mm["spam_recall"])

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = np.arange(len(groups_order))
    w = 0.34
    b1 = ax.bar(x - w / 2, mf1_vals, w, label="Macro-F1", color=BLUE)
    b2 = ax.bar(x + w / 2, rec_vals, w, label="Spam recall", color=GREEN)
    ax.bar_label(b1, fmt="%.3f", fontsize=9, padding=3)
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=3)
    ax.set_xticks(x, groups_order, fontsize=9)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_title(f"Domain shift: UCI benchmark vs. unseen local synthetic probes (threshold = 5/6)", pad=34)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig4_domain_gap.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=None, help="Path to SMSSpamCollection file")
    parser.add_argument("--skip-download", action="store_true", help="Do not download if missing")
    args = parser.parse_args()
    run_all(args.data, args.skip_download)


if __name__ == "__main__":
    main()
