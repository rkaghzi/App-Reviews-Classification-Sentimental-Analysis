import argparse
import time
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from src.evaluate import SENT_LABELS, TYPE_LABELS, compute_task_metrics, save_predictions
from src.models import JointMultiTaskTransformer
from src.separate_transformers import compute_class_weights
from src.utils import load_config, set_seed


class JointDataset(Dataset):
    # PyTorch dataset returning -100 for masked labels
    def __init__(self, texts: list[str], types: list[int], sents: list[int], tokenizer, max_len: int):
        self.enc = tokenizer(texts, truncation=True, padding="max_length", max_length=max_len, return_tensors="pt")
        self.types = torch.tensor(types, dtype=torch.long)
        self.sents = torch.tensor(sents, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.types)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "type_label": self.types[idx],
            "sent_label": self.sents[idx],
        }


def train_joint(
    model_name: str,
    seed: int,
    lr: float,
    batch_size: int,
    epochs: int,
    max_len: int,
    lambda_type: float,
    lambda_sent: float,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    smoke_test: bool = False,
) -> tuple[JointMultiTaskTransformer, AutoTokenizer, float, list[str], list[str]]:
    # Train shared-encoder joint multi-task transformer with masked weighted cross-entropy
    set_seed(seed)
    t2id = {lbl: i for i, lbl in enumerate(TYPE_LABELS)}
    s2id = {lbl: i for i, lbl in enumerate(SENT_LABELS)}

    tr_sub = train_df.head(32).reset_index(drop=True) if smoke_test else train_df
    if smoke_test:
        epochs = 15

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_t = [t2id.get(x, -100) for x in tr_sub["requirement_type"]]
    tr_s = [s2id.get(x, -100) for x in tr_sub["sentiment"]]
    tr_loader = DataLoader(JointDataset(tr_sub["clean_text"].tolist(), tr_t, tr_s, tokenizer, max_len), batch_size=batch_size, shuffle=True)

    va_t = [t2id.get(x, -100) for x in val_df["requirement_type"]]
    va_s = [s2id.get(x, -100) for x in val_df["sentiment"]]
    va_loader = DataLoader(JointDataset(val_df["clean_text"].tolist(), va_t, va_s, tokenizer, max_len), batch_size=batch_size, shuffle=False)

    model = JointMultiTaskTransformer(model_name).to(device)
    w_type = compute_class_weights(tr_sub[tr_sub["requirement_type"] != "MASKED"]["requirement_type"].tolist(), TYPE_LABELS).to(device)
    w_sent = compute_class_weights(tr_sub[tr_sub["sentiment"] != "MASKED"]["sentiment"].tolist(), SENT_LABELS).to(device)
    crit_type = nn.CrossEntropyLoss(weight=w_type, ignore_index=-100)
    crit_sent = nn.CrossEntropyLoss(weight=w_sent, ignore_index=-100)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_mean_f1, best_pt, best_ps, best_state = -1.0, [], [], None
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            lt, ls = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss_t = crit_type(lt, batch["type_label"].to(device))
            loss_s = crit_sent(ls, batch["sent_label"].to(device))
            loss = lambda_type * loss_t + lambda_sent * loss_s
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        if smoke_test:
            print(f"[Smoke Joint] Epoch {ep+1}/{epochs} | Loss: {total_loss/len(tr_loader):.4f}")
            continue

        model.eval()
        pt_idx, ps_idx = [], []
        with torch.no_grad():
            for batch in va_loader:
                lt, ls = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                pt_idx.extend(lt.argmax(dim=-1).cpu().tolist())
                ps_idx.extend(ls.argmax(dim=-1).cpu().tolist())

        pt = [TYPE_LABELS[i] for i in pt_idx]
        ps = [SENT_LABELS[i] for i in ps_idx]
        mt = compute_task_metrics(val_df["requirement_type"].tolist(), pt, TYPE_LABELS)
        ms = compute_task_metrics(val_df["sentiment"].tolist(), ps, SENT_LABELS)
        mean_f1 = 0.5 * (mt["macro_f1"] + ms["macro_f1"])
        if mean_f1 > best_mean_f1:
            best_mean_f1, best_pt, best_ps = mean_f1, pt, ps
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tokenizer, best_mean_f1, best_pt, best_ps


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
    _, _, mean_f1, pt, ps = train_joint(args.model, args.seed, args.lr, cfg["training"]["batch_size"], cfg["training"]["epochs"], cfg["training"]["max_length"], cfg["training"]["lambda_type"], cfg["training"]["lambda_sent"], tr_df, va_df, device, args.smoke_test)
    if not args.smoke_test:
        out_p = Path(cfg["paths"]["predictions_dir"]) / f"joint_{args.model.split('-')[0]}_val_seed{args.seed}.csv"
        save_predictions(va_df["sentence_id"].tolist(), va_df["requirement_type"].tolist(), pt, va_df["sentiment"].tolist(), ps, f"joint_{args.model}", args.seed, "val", out_p)
        print(f"Joint {args.model} Val | Mean Macro-F1: {mean_f1:.4f} | Time: {time.perf_counter()-t0:.1f}s")
