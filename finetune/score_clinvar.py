import os
import sys

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
BERT_RBP_ROOT = os.path.join(PROJECT_ROOT, "bert-rbp")
sys.path.insert(0, os.path.join(BERT_RBP_ROOT, "src"))
sys.path.insert(0, os.path.join(BERT_RBP_ROOT, "motif"))

from motif_utils import seq2kmer  # noqa: E402
from transformers_DNABERT import BertConfig, BertForSequenceClassification, DNATokenizer  # noqa: E402

RBPS = ["TARDBP", "FUS", "RBFOX2", "PUM2", "IGF2BP1"]
K = 3
MAX_LENGTH = 101
BATCH_SIZE = 32


def encode_batch(tokenizer, seqs):
    kmer_strs = [seq2kmer(s, K) for s in seqs]
    input_ids, attention_masks = [], []
    for kmer_str in kmer_strs:
        inputs = tokenizer.encode_plus(kmer_str, None, add_special_tokens=True, max_length=MAX_LENGTH)
        ids = inputs["input_ids"]
        mask = [1] * len(ids)
        pad_len = MAX_LENGTH - len(ids)
        ids = ids + [0] * pad_len
        mask = mask + [0] * pad_len
        input_ids.append(ids)
        attention_masks.append(mask)
    return torch.tensor(input_ids), torch.tensor(attention_masks)


def score_sequences(model, tokenizer, seqs, device):
    probs = []
    softmax = torch.nn.Softmax(dim=1)
    with torch.no_grad():
        for i in range(0, len(seqs), BATCH_SIZE):
            batch = seqs[i:i + BATCH_SIZE]
            input_ids, attention_mask = encode_batch(tokenizer, batch)
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask)[0]
            probs.append(softmax(logits)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def main():
    device = torch.device("cpu")
    for rbp in RBPS:
        model_dir = os.path.join(BERT_RBP_ROOT, "sample_dataset", rbp, "finetuned_model")
        windows_path = os.path.join(PROJECT_ROOT, "data", "eclips", rbp, f"{rbp}.clinvar_windows.csv")

        df = pd.read_csv(windows_path)
        print(f"{rbp}: scoring {len(df)} variants")

        tokenizer = DNATokenizer.from_pretrained(model_dir)
        config = BertConfig.from_pretrained(model_dir)
        model = BertForSequenceClassification.from_pretrained(model_dir, config=config)
        model.to(device)
        model.eval()

        df["p_ref"] = score_sequences(model, tokenizer, df["ref_seq"].tolist(), device)
        df["p_alt"] = score_sequences(model, tokenizer, df["alt_seq"].tolist(), device)
        df["delta"] = df["p_alt"] - df["p_ref"]

        out_path = os.path.join(PROJECT_ROOT, "data", "eclips", rbp, f"{rbp}.clinvar_scored.csv")
        df.to_csv(out_path, index=False)
        print(f"{rbp}: wrote {out_path}, mean|delta|={df['delta'].abs().mean():.4f}")


if __name__ == "__main__":
    main()
