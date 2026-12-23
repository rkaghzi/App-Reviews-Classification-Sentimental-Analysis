from collections import Counter
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from src.evaluate import SENT_LABELS, TYPE_LABELS, compute_task_metrics


def majority_vote(preds_list: list[list[str]]) -> list[str]:
    # Compute per-sample majority vote across seeds
    return [Counter(col).most_common(1)[0][0] for col in zip(*preds_list)]


def run_mcnemar(y_true: list[str], pred_a: list[str], pred_b: list[str]) -> float:
    # Run McNemar's test on unmasked rows and return p-value
    valid = [i for i, y in enumerate(y_true) if y != "MASKED"]
    n01 = sum(1 for i in valid if pred_a[i] == y_true[i] and pred_b[i] != y_true[i])
    n10 = sum(1 for i in valid if pred_a[i] != y_true[i] and pred_b[i] == y_true[i])
    n00 = sum(1 for i in valid if pred_a[i] != y_true[i] and pred_b[i] != y_true[i])
    n11 = sum(1 for i in valid if pred_a[i] == y_true[i] and pred_b[i] == y_true[i])
    res = mcnemar([[n11, n10], [n01, n00]], exact=(n01 + n10) < 25)
    return float(res.pvalue)


def bootstrap_macro_f1_diff(
    df_meta: pd.DataFrame,
    y_true: list[str],
    pred_a: list[str],
    pred_b: list[str],
    labels: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    # Bootstrap 95% CI for Macro-F1(pred_a) - Macro-F1(pred_b), resampling by review_id
    rng = np.random.default_rng(seed)
    rids = df_meta["review_id"].unique()
    rid_to_idx = df_meta.groupby("review_id").indices

    diffs = []
    for _ in range(n_boot):
        sampled_rids = rng.choice(rids, size=len(rids), replace=True)
        idx = np.concatenate([rid_to_idx[r] for r in sampled_rids])
        yt = [y_true[i] for i in idx]
        pa = [pred_a[i] for i in idx]
        pb = [pred_b[i] for i in idx]
        fa = compute_task_metrics(yt, pa, labels)["macro_f1"]
        fb = compute_task_metrics(yt, pb, labels)["macro_f1"]
        diffs.append(fa - fb)

    diffs = np.sort(diffs)
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def holm_correct(p_values: list[float]) -> list[float]:
    # Apply Holm-Bonferroni correction
    _, corrected, _, _ = multipletests(p_values, method="holm")
    return [float(p) for p in corrected]
