import platform
import time
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.models import JointMultiTaskTransformer


def count_parameters(model: torch.nn.Module) -> int:
    # Count total trainable/non-trainable parameters
    return sum(p.numel() for p in model.parameters())


def measure_latency_ms(
    model_name: str,
    joint: bool = True,
    n_warmup: int = 10,
    n_runs: int = 50,
) -> dict:
    # Measure median batch-size-1 inference latency (ms) for both labels
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    enc = tokenizer("The app crashes when I open settings.", return_tensors="pt", truncation=True, max_length=128)
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    if joint:
        model = JointMultiTaskTransformer(model_name).to(device).eval()
        params = count_parameters(model)
    else:
        m_type = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3).to(device).eval()
        m_sent = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3).to(device).eval()
        params = count_parameters(m_type) + count_parameters(m_sent)

    with torch.no_grad():
        for _ in range(n_warmup):
            if joint:
                model(input_ids, attention_mask)
            else:
                m_type(input_ids, attention_mask)
                m_sent(input_ids, attention_mask)

        times = []
        for _ in range(n_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if joint:
                model(input_ids, attention_mask)
            else:
                m_type(input_ids, attention_mask)
                m_sent(input_ids, attention_mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "model": model_name,
        "setup": "joint" if joint else "separate",
        "device": str(device),
        "hardware": platform.processor(),
        "total_params": params,
        "median_latency_ms": float(np.median(times)),
    }


if __name__ == "__main__":
    for enc in ["distilbert-base-uncased", "bert-base-uncased"]:
        for is_joint in [False, True]:
            print(measure_latency_ms(enc, joint=is_joint))
