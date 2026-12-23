import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from src.utils import get_logger, load_config

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
USER_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
WS_RE = re.compile(r"\s+")

VALID_TYPES = {"UI", "Functional", "Non-Functional", "MASKED"}
VALID_SENTS = {"Positive", "Negative", "Neutral", "MASKED"}


def clean_text(text: str) -> str:
    # Normalize whitespace and mask URLs/handles while keeping emojis and punctuation
    s = str(text)
    s = URL_RE.sub("[URL]", s)
    s = USER_RE.sub("[USER]", s)
    s = WS_RE.sub(" ", s).strip()
    return s


def _build_group_ids(df: pd.DataFrame) -> pd.Series:
    # Union-find over review_id so reviews sharing any clean_text stay in the same group
    parent = {rid: rid for rid in df["review_id"].unique()}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, grp in df.groupby("clean_text"):
        rids = grp["review_id"].unique()
        if len(rids) > 1:
            first = rids[0]
            for other in rids[1:]:
                union(first, other)

    return df["review_id"].map(find)


def run_pipeline(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    # Execute Phase 4 data cleaning, merging, deduplication, and stratified group splitting
    cfg = load_config(config_path)
    logger = get_logger("data")

    raw_df = pd.read_csv(cfg["paths"]["raw_data"])
    map_df = pd.read_csv(cfg["paths"]["label_mapping"])

    # Map (domain, category) -> requirement_type
    map_dict = {}
    for _, r in map_df.iterrows():
        cat_key = "NaN" if pd.isna(r["category"]) or str(r["category"]) == "NaN" else str(r["category"])
        map_dict[(str(r["domain"]), cat_key)] = str(r["requirement_type"])

    raw_df["cat_key"] = raw_df["category"].apply(lambda x: "NaN" if pd.isna(x) else str(x))
    raw_df["req_type"] = [
        map_dict[(str(d), c)] for d, c in zip(raw_df["domain"], raw_df["cat_key"])
    ]
    raw_df["sent_label"] = raw_df.apply(
        lambda r: "Neutral" if not r["is_opinion"] else str(r["sentiment"]).capitalize(),
        axis=1,
    )
    raw_df["clean_text"] = raw_df["sentence"].apply(clean_text)

    # Merge rows to one per sentence_id; mask conflicting types or sentiments
    merged_rows = []
    masked_type_conflicts = 0
    masked_sent_conflicts = 0
    dropped_both_masked = 0

    for sid, grp in raw_df.groupby("sentence_id", sort=False):
        types = set(grp["req_type"]) - {"MASKED"}
        sents = set(grp["sent_label"]) - {"MASKED"}

        if len(types) > 1:
            req_type = "MASKED"
            masked_type_conflicts += 1
        elif len(types) == 1:
            req_type = next(iter(types))
        else:
            req_type = "MASKED"

        if len(sents) > 1:
            sent_label = "MASKED"
            masked_sent_conflicts += 1
        elif len(sents) == 1:
            sent_label = next(iter(sents))
        else:
            sent_label = "MASKED"

        if req_type == "MASKED" and sent_label == "MASKED":
            dropped_both_masked += 1
            continue

        first = grp.iloc[0]
        merged_rows.append(
            {
                "sentence_id": sid,
                "review_id": str(first["review_id"]),
                "domain": str(first["domain"]),
                "clean_text": str(first["clean_text"]),
                "requirement_type": req_type,
                "sentiment": sent_label,
            }
        )

    logger.info(f"Masked type conflicts: {masked_type_conflicts}")
    logger.info(f"Masked sentiment conflicts: {masked_sent_conflicts}")
    logger.info(f"Dropped sentences (both masked): {dropped_both_masked}")

    df = pd.DataFrame(merged_rows)

    # Within a review, keep one copy of a repeated cleaned text
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["review_id", "clean_text"]).reset_index(drop=True)
    logger.info(f"Dropped intra-review duplicate texts: {before_dedup - len(df)}")

    # Group reviews sharing identical cleaned text and split with StratifiedGroupKFold
    df["group_id"] = _build_group_ids(df)
    df["stratum"] = df["requirement_type"] + "_" + df["sentiment"]

    n_splits = cfg["split"]["n_splits"]
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=cfg["split"]["seed"])

    fold_ids = pd.Series(-1, index=df.index)
    for fold, (_, test_idx) in enumerate(sgkf.split(df, df["stratum"], df["group_id"])):
        fold_ids.iloc[test_idx] = fold

    train_f = cfg["split"]["train_folds"]
    val_f = cfg["split"]["val_folds"]

    def assign_split(f: int) -> str:
        if f < train_f:
            return "train"
        if f < train_f + val_f:
            return "val"
        return "test"

    df["split"] = fold_ids.map(assign_split)

    # Save processed dataset and split IDs
    proc_dir = Path(cfg["paths"]["processed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(proc_dir / "aware_clean.csv", index=False)
    df[["sentence_id", "review_id", "split"]].to_csv(splits_dir / "split_ids.csv", index=False)
    logger.info(f"Saved {len(df)} rows to {proc_dir / 'aware_clean.csv'}")
    return df


if __name__ == "__main__":
    out = run_pipeline()
    for sp in ["train", "val", "test"]:
        sub = out[out["split"] == sp]
        print(f"\n=== {sp.upper()} (n={len(sub)}) ===")
        print("Type:\n", sub["requirement_type"].value_counts().to_dict())
        print("Sentiment:\n", sub["sentiment"].value_counts().to_dict())
