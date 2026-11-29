import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    accuracy_score,
)

RBPS = ["TARDBP", "FUS", "RBFOX2", "PUM2", "IGF2BP1"]
BASE = os.path.join(os.path.dirname(__file__), "..", "bert-rbp", "sample_dataset")

rows = []
for rbp in RBPS:
    pred_path = os.path.join(BASE, rbp, "finetuned_model", "pred_results.npy")
    labels_path = os.path.join(BASE, rbp, "test_sample_finetune", "dev.tsv")

    probs = np.load(pred_path)
    labels = pd.read_csv(labels_path, sep="\t")["label"].values

    assert len(probs) == len(labels), f"{rbp}: pred/label length mismatch ({len(probs)} vs {len(labels)})"

    # matches run_finetune.py's own thresholding: argmax(logits) == (prob_class1 > 0.5)
    preds = (probs > 0.5).astype(int)

    metrics = {
        "rbp": rbp,
        "n_test": len(labels),
        "test_auc": roc_auc_score(labels, probs),
        "test_auprc": average_precision_score(labels, probs),
        "test_f1": f1_score(labels, preds),
        "test_mcc": matthews_corrcoef(labels, preds),
        "test_precision": precision_score(labels, preds),
        "test_recall": recall_score(labels, preds),
        "test_acc": accuracy_score(labels, preds),
    }
    rows.append(metrics)
    print(rbp, {k: round(v, 3) if isinstance(v, float) else v for k, v in metrics.items()})

out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(out_dir, exist_ok=True)
pd.DataFrame(rows).to_csv(os.path.join(out_dir, "test_auc_summary.csv"), index=False)
print("wrote", os.path.join(out_dir, "test_auc_summary.csv"))
