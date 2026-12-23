import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from src.evaluate import SENT_LABELS, TYPE_LABELS, compute_task_metrics, evaluate_predictions, save_predictions
from src.utils import get_logger, load_config, set_seed


class SingleTaskDataset(Dataset):
    # PyTorch dataset for single-task transformer classification
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def compute_class_weights(labels: list[str], label_list: list[str]) -> torch.Tensor:
    # Inverse-frequency class weights from training split only
    counts = np.array([labels.count(lbl) for lbl in label_list], dtype=np.float32)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(label_list) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_single_task(
    model_name: str,
    task: str,
    seed: int,
    lr: float,
    batch_size: int,
    epochs: int,
    max_len: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    smoke_test: bool = False,
) -> tuple[AutoModelForSequenceClassification, AutoTokenizer, float, list[str]]:
    # Fine-tune one transformer for either requirement_type or sentiment
    set_seed(seed)
    label_list = TYPE_LABELS if task == "type" else SENT_LABELS
    col = "requirement_type" if task == "type" else "sentiment"
    label2id = {lbl: i for i, lbl in enumerate(label_list)}

    tr_sub = train_df[train_df[col] != "MASKED"].reset_index(drop=True)
    if smoke_test:
        tr_sub = tr_sub.head(32)
        epochs = 15

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_ds = SingleTaskDataset(tr_sub["clean_text"].tolist(), [label2id[x] for x in tr_sub[col]], tokenizer, max_len)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    val_ds = SingleTaskDataset(val_df["clean_text"].tolist(), [0] * len(val_df), tokenizer, max_len)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(label_list)).to(device)
    weights = compute_class_weights(tr_sub[col].tolist(), label_list).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_f1, best_preds, best_state = -1.0, [], None
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
            loss = criterion(logits, batch["labels"].to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        if smoke_test:
            print(f"[Smoke {task}] Epoch {ep+1}/{epochs} | Loss: {total_loss/len(tr_loader):.4f}")
            continue

        model.eval()
        preds_idx = []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
                preds_idx.extend(logits.argmax(dim=-1).cpu().tolist())
        pred_labels = [label_list[i] for i in preds_idx]
        m = compute_task_metrics(val_df[col].tolist(), pred_labels, label_list)
        if m["macro_f1"] > best_f1:
            best_f1 = m["macro_f1"]
            best_preds = pred_labels
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tokenizer, best_f1, best_preds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    cfg = load_config("configs/base.yaml")
    df = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "aware_clean.csv")
    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    _, _, f1_t, p_t = train_single_task(args.model, "type", args.seed, args.lr, cfg["training"]["batch_size"], cfg["training"]["epochs"], cfg["training"]["max_length"], tr_df, va_df, device, args.smoke_test)
    _, _, f1_s, p_s = train_single_task(args.model, "sent", args.seed, args.lr, cfg["training"]["batch_size"], cfg["training"]["epochs"], cfg["training"]["max_length"], tr_df, va_df, device, args.smoke_test)
    if not args.smoke_test:
        out_p = Path(cfg["paths"]["predictions_dir"]) / f"sep_{args.model.split('-')[0]}_val_seed{args.seed}.csv"
        save_predictions(va_df["sentence_id"].tolist(), va_df["requirement_type"].tolist(), p_t, va_df["sentiment"].tolist(), p_s, f"sep_{args.model}", args.seed, "val", out_p)
        print(f"Separate {args.model} Val | Type F1: {f1_t:.4f} | Sent F1: {f1_s:.4f} | Time: {time.perf_counter()-t0:.1f}s")
