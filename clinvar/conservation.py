import os

import numpy as np
import pandas as pd
import pyBigWig
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RBPS = ["TARDBP", "FUS", "RBFOX2", "PUM2", "IGF2BP1"]
NONCODING_CONSEQUENCES = {
    "intron_variant", "3_prime_UTR_variant", "5_prime_UTR_variant", "non-coding_transcript_variant",
}
PHYLOP_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/hg38.phyloP100way.bw"


def load_consequence_lookup():
    mc = pd.read_csv(
        os.path.join(PROJECT, "data", "clinvar_consequence.tsv"),
        sep="\t", names=["chrom", "pos", "mc"], dtype=str,
    )
    mc["chrom"] = "chr" + mc["chrom"]
    mc["pos"] = mc["pos"].astype(int)
    mc["consequence"] = mc["mc"].str.split("|").str[-1]
    return mc.drop_duplicates(subset=["chrom", "pos"])


def build_combined_restricted_set(rbp, mc_lookup):
    g = pd.read_csv(os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_scored_grouped.csv"))
    g["label"] = (g.clnsig == "Pathogenic").astype(int)
    g = g.merge(mc_lookup[["chrom", "pos", "consequence"]], on=["chrom", "pos"], how="left")
    near_binding_site = g.in_peak | g.in_near_peak
    is_noncoding = g.consequence.isin(NONCODING_CONSEQUENCES)
    return g[near_binding_site & is_noncoding].copy()


def fetch_conservation(bw, chrom, pos):
    try:
        val = bw.values(chrom, pos - 1, pos)[0]
    except RuntimeError:
        return np.nan
    return val if val is not None else np.nan


def main():
    mc_lookup = load_consequence_lookup()
    bw = pyBigWig.open(PHYLOP_URL)

    rows = []
    for rbp in RBPS:
        d = build_combined_restricted_set(rbp, mc_lookup)
        d["conservation"] = [fetch_conservation(bw, c, p) for c, p in zip(d.chrom, d.pos)]
        d = d.dropna(subset=["conservation"])

        out_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_combined_conservation.csv")
        d.to_csv(out_path, index=False)

        if d.label.nunique() < 2 or len(d) < 20:
            rows.append({"rbp": rbp, "n": len(d), "n_pathogenic": int(d.label.sum()),
                         "conservation_only_auroc": np.nan, "delta_coef": np.nan})
            print(rbp, "too few examples, skipped:", len(d))
            continue

        conservation_auroc = roc_auc_score(d.label, d.conservation)

        X = d[["conservation"]].values
        X_std = (X - X.mean(axis=0)) / X.std(axis=0)
        abs_delta = d.delta.abs().values
        abs_delta_std = (abs_delta - abs_delta.mean()) / abs_delta.std()
        X_full = np.column_stack([X_std, abs_delta_std])

        model = LogisticRegression()
        model.fit(X_full, d.label)
        delta_coef = model.coef_[0][1]

        # crude significance check via bootstrap resampling of the coefficient sign/magnitude
        boot_coefs = []
        rng = np.random.default_rng(0)
        n = len(d)
        for _ in range(200):
            idx = rng.integers(0, n, n)
            try:
                m = LogisticRegression().fit(X_full[idx], d.label.values[idx])
                boot_coefs.append(m.coef_[0][1])
            except ValueError:
                continue
        boot_coefs = np.array(boot_coefs)
        ci_low, ci_high = np.percentile(boot_coefs, [2.5, 97.5])

        rows.append({
            "rbp": rbp, "n": len(d), "n_pathogenic": int(d.label.sum()),
            "conservation_only_auroc": conservation_auroc,
            "delta_coef": delta_coef, "delta_coef_ci_low": ci_low, "delta_coef_ci_high": ci_high,
        })
        print(rbp, f"n={len(d)}", f"conservation_auroc={conservation_auroc:.3f}",
              f"delta_coef={delta_coef:.3f}", f"95%CI=[{ci_low:.3f},{ci_high:.3f}]")

    bw.close()
    summary = pd.DataFrame(rows)
    out_path = os.path.join(PROJECT, "results", "clinvar_conservation_summary.csv")
    summary.to_csv(out_path, index=False)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
