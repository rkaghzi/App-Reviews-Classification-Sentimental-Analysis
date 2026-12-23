from pathlib import Path
import pandas as pd
from src.utils import load_config


def generate_dataset_table(config_path: str = "configs/base.yaml") -> pd.DataFrame:
    # Generate dataset statistics per split as CSV and LaTeX
    cfg = load_config(config_path)
    df = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "aware_clean.csv")
    tables_dir = Path(cfg["paths"]["tables_dir"])
    tables_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        t_counts = sub["requirement_type"].value_counts().to_dict()
        s_counts = sub["sentiment"].value_counts().to_dict()
        rows.append(
            {
                "Split": sp,
                "Total": len(sub),
                "UI": t_counts.get("UI", 0),
                "Functional": t_counts.get("Functional", 0),
                "Non-Functional": t_counts.get("Non-Functional", 0),
                "Type_Masked": t_counts.get("MASKED", 0),
                "Positive": s_counts.get("Positive", 0),
                "Negative": s_counts.get("Negative", 0),
                "Neutral": s_counts.get("Neutral", 0),
                "Sent_Masked": s_counts.get("MASKED", 0),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(tables_dir / "dataset_stats.csv", index=False)
    out_df.to_latex(tables_dir / "dataset_stats.tex", index=False)
    return out_df


if __name__ == "__main__":
    print(generate_dataset_table())
