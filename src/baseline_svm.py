import json
import time
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from src.evaluate import SENT_LABELS, TYPE_LABELS, compute_task_metrics, evaluate_predictions, save_predictions
from src.utils import get_logger, load_config, set_seed


def run_svm(config_path: str = "configs/base.yaml", eval_test: bool = False) -> dict:
    # Train and tune TF-IDF + LinearSVC baselines on train/val (and optionally evaluate test)
    cfg = load_config(config_path)
    logger = get_logger("svm")
    set_seed(cfg["split"]["seed"])

    df = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "aware_clean.csv")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    t0 = time.perf_counter()
    vec = TfidfVectorizer(ngram_range=tuple(cfg["svm"]["ngram_range"]))
    x_train_all = vec.fit_transform(train_df["clean_text"])
    x_val_all = vec.transform(val_df["clean_text"])
    x_test_all = vec.transform(test_df["clean_text"])

    # Tune C separately for requirement_type and sentiment on validation Macro-F1
    best_c_type, best_f1_type, best_clf_type = None, -1.0, None
    type_mask_tr = (train_df["requirement_type"] != "MASKED").to_numpy()
    for c in cfg["svm"]["c_values"]:
        clf = LinearSVC(C=c, class_weight="balanced", random_state=cfg["split"]["seed"], max_iter=5000)
        clf.fit(x_train_all[type_mask_tr], train_df.loc[type_mask_tr, "requirement_type"])
        preds = clf.predict(x_val_all)
        m = compute_task_metrics(val_df["requirement_type"].tolist(), preds.tolist(), TYPE_LABELS)
        if m["macro_f1"] > best_f1_type:
            best_f1_type, best_c_type, best_clf_type = m["macro_f1"], c, clf

    best_c_sent, best_f1_sent, best_clf_sent = None, -1.0, None
    sent_mask_tr = (train_df["sentiment"] != "MASKED").to_numpy()
    for c in cfg["svm"]["c_values"]:
        clf = LinearSVC(C=c, class_weight="balanced", random_state=cfg["split"]["seed"], max_iter=5000)
        clf.fit(x_train_all[sent_mask_tr], train_df.loc[sent_mask_tr, "sentiment"])
        preds = clf.predict(x_val_all)
        m = compute_task_metrics(val_df["sentiment"].tolist(), preds.tolist(), SENT_LABELS)
        if m["macro_f1"] > best_f1_sent:
            best_f1_sent, best_c_sent, best_clf_sent = m["macro_f1"], c, clf

    runtime_sec = time.perf_counter() - t0
    logger.info(f"Best C_type={best_c_type} (val Macro-F1={best_f1_type:.4f}), C_sent={best_c_sent} (val Macro-F1={best_f1_sent:.4f})")

    val_pred_type = best_clf_type.predict(x_val_all).tolist()
    val_pred_sent = best_clf_sent.predict(x_val_all).tolist()
    val_path = Path(cfg["paths"]["predictions_dir"]) / "svm_val_seed42.csv"
    save_predictions(
        val_df["sentence_id"].tolist(),
        val_df["requirement_type"].tolist(),
        val_pred_type,
        val_df["sentiment"].tolist(),
        val_pred_sent,
        "svm",
        42,
        "val",
        val_path,
    )
    val_metrics = evaluate_predictions(pd.read_csv(val_path))
    val_metrics["best_c_type"] = best_c_type
    val_metrics["best_c_sent"] = best_c_sent
    val_metrics["runtime_sec"] = runtime_sec

    metrics_dir = Path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "svm_val.json", "w", encoding="utf-8") as f:
        json.dump(val_metrics, f, indent=2)

    if eval_test:
        test_pred_type = best_clf_type.predict(x_test_all).tolist()
        test_pred_sent = best_clf_sent.predict(x_test_all).tolist()
        test_path = Path(cfg["paths"]["predictions_dir"]) / "svm_test_seed42.csv"
        save_predictions(
            test_df["sentence_id"].tolist(),
            test_df["requirement_type"].tolist(),
            test_pred_type,
            test_df["sentiment"].tolist(),
            test_pred_sent,
            "svm",
            42,
            "test",
            test_path,
        )
        test_metrics = evaluate_predictions(pd.read_csv(test_path))
        with open(metrics_dir / "svm_test.json", "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, indent=2)

    return val_metrics


if __name__ == "__main__":
    res = run_svm()
    print(f"SVM Val | Type Macro-F1: {res['type']['macro_f1']:.4f} | Sent Macro-F1: {res['sentiment']['macro_f1']:.4f} | Joint Acc: {res['joint_accuracy']:.4f}")
