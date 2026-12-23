import pandas as pd
from src.data import VALID_SENTS, VALID_TYPES, clean_text


def test_emoji_survives():
    # Verify emojis, contractions, and punctuation survive while URLs/handles are masked
    raw = "I can't open https://example.com @user123 😊!!!"
    cleaned = clean_text(raw)
    assert "[URL]" in cleaned
    assert "[USER]" in cleaned
    assert "😊" in cleaned
    assert "can't" in cleaned
    assert "!!!" in cleaned


def test_splits_integrity():
    # Verify no review or duplicate text crosses splits and all labels are valid
    df = pd.read_csv("data/processed/aware_clean.csv")
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    assert set(train_df["review_id"]).isdisjoint(set(val_df["review_id"]))
    assert set(train_df["review_id"]).isdisjoint(set(test_df["review_id"]))
    assert set(val_df["review_id"]).isdisjoint(set(test_df["review_id"]))

    assert set(train_df["clean_text"]).isdisjoint(set(val_df["clean_text"]))
    assert set(train_df["clean_text"]).isdisjoint(set(test_df["clean_text"]))
    assert set(val_df["clean_text"]).isdisjoint(set(test_df["clean_text"]))

    assert set(df["requirement_type"]).issubset(VALID_TYPES)
    assert set(df["sentiment"]).issubset(VALID_SENTS)
