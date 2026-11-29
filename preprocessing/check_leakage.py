import os
import subprocess
import shutil

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RBPS = ["TARDBP", "FUS", "RBFOX2", "PUM2", "IGF2BP1"]
WORK_DIR = os.path.join(PROJECT, "data", "mmseqs_leakage")

# "paper" = settings from the BERT-RBP paper (E-value 0.001 only). On 101nt windows this
# mostly groups Alu/SINE repeats, so "strict95" adds a 95% identity floor to catch real
# near-duplicates.
CONFIGS = {
    "paper": {"min_seq_id": 0.0, "e_value": 0.001, "cov": 0.8, "cov_mode": 0},
    "strict95": {"min_seq_id": 0.95, "e_value": 0.001, "cov": 0.9, "cov_mode": 0},
}


def build_fasta(rbp):
    out_path = os.path.join(WORK_DIR, f"{rbp}.fasta")
    if not os.path.exists(out_path):
        with open(out_path, "w") as f:
            for split in ("train", "val", "test"):
                df = pd.read_csv(os.path.join(PROJECT, "processed", rbp, f"{split}_bertrbp.csv"))
                for i, row in df.iterrows():
                    f.write(f">{rbp}_{split}_{i}\n{row.seq}\n")
    return out_path


def run_cluster(rbp, fasta_path, config_name, config):
    prefix = os.path.join(WORK_DIR, f"{rbp}_{config_name}_clu")
    tmp = os.path.join(WORK_DIR, f"{rbp}_{config_name}_tmp")
    cmd = (
        f"mmseqs easy-cluster {fasta_path} {prefix} {tmp} "
        f"--min-seq-id {config['min_seq_id']} -e {config['e_value']} "
        f"-c {config['cov']} --cov-mode {config['cov_mode']} --dbtype 2 -v 1"
    )
    subprocess.run(cmd, shell=True, check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return f"{prefix}_cluster.tsv"


def check_cross_split(rbp, config_name, cluster_tsv):
    df = pd.read_csv(cluster_tsv, sep="\t", names=["rep", "member"])
    df["split"] = df["member"].str.split("_").str[1]
    total_seqs = len(df)
    cluster_sizes = df.groupby("rep").size()
    multi = df[df["rep"].isin(cluster_sizes[cluster_sizes > 1].index)]
    cross_split = multi.groupby("rep")["split"].nunique()
    bad_reps = cross_split[cross_split > 1].index
    leaked = df[df["rep"].isin(bad_reps)]
    return {
        "rbp": rbp,
        "config": config_name,
        "n_sequences": total_seqs,
        "n_clusters_multi_member": int((cluster_sizes > 1).sum()),
        "n_cross_split_clusters": len(bad_reps),
        "n_sequences_involved": leaked["member"].nunique(),
        "pct_involved": leaked["member"].nunique() / total_seqs * 100,
    }, leaked


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    rows = []
    for rbp in RBPS:
        fasta = build_fasta(rbp)
        for config_name, config in CONFIGS.items():
            print(f"=== {rbp} ({config_name}) ===")
            cluster_tsv = run_cluster(rbp, fasta, config_name, config)
            summary, leaked = check_cross_split(rbp, config_name, cluster_tsv)
            rows.append(summary)
            print(summary)
            if len(leaked) > 0:
                leaked.to_csv(os.path.join(WORK_DIR, f"{rbp}_{config_name}_leaked_pairs.csv"), index=False)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(WORK_DIR, "leakage_summary.csv"), index=False)
    print("\nwrote", os.path.join(WORK_DIR, "leakage_summary.csv"))
    print(out)


if __name__ == "__main__":
    main()
