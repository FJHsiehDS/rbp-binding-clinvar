import os
import subprocess

import pandas as pd
from pyfaidx import Fasta

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RBPS = ["TARDBP", "FUS", "RBFOX2", "PUM2", "IGF2BP1"]
WINDOW, FLANK = 101, 50
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

# Merge P/LP and B/LB into two classes, as most variant-effect benchmarks do.
PATHOGENIC_LABELS = {"Pathogenic", "Pathogenic/Likely_pathogenic", "Pathogenic,_low_penetrance"}
BENIGN_LABELS = {"Benign", "Benign/Likely_benign"}


def revcomp(seq):
    return seq.translate(COMPLEMENT)[::-1]


def fasta_chrom(chrom):
    return chrom[3:] if chrom.startswith("chr") else chrom


def build_clinvar_bed():
    out_path = os.path.join(PROJECT, "data", "clinvar.bed")
    vcf_path = os.path.join(PROJECT, "data", "clinvar_snv_filtered.vcf.gz")
    cmd = (
        f"bcftools query -f '%CHROM\\t%POS0\\t%POS\\t%REF\\t%ALT\\t%INFO/CLNSIG\\t%INFO/GENEINFO\\n' "
        f"{vcf_path}"
    )
    result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
    cols = ["chrom", "start", "end", "ref", "alt", "clnsig", "geneinfo"]
    rows = [line.split("\t") for line in result.stdout.strip().split("\n")]
    df = pd.DataFrame(rows, columns=cols)
    df["chrom"] = "chr" + df["chrom"]
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)
    df.to_csv(out_path, sep="\t", header=False, index=False)
    print(f"wrote {len(df)} ClinVar SNVs to {out_path}")
    return df


def build_consequence_table():
    # MC (molecular consequence) per variant, used by the non-coding filter downstream
    out_path = os.path.join(PROJECT, "data", "clinvar_consequence.tsv")
    vcf_path = os.path.join(PROJECT, "data", "clinvar_snv_filtered.vcf.gz")
    cmd = f"bcftools query -f '%CHROM\\t%POS\\t%INFO/MC\\n' {vcf_path} > {out_path}"
    subprocess.run(cmd, shell=True, check=True)
    print(f"wrote {out_path}")


def restrict_genes_for_rbp(rbp):
    gene_hits_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.gene_hits.bed")
    gene_hits_cols = ["p_chrom", "p_start", "p_end", "g_chrom", "g_start", "g_end", "gene_id", "score", "strand"]
    gene_hits = pd.read_csv(gene_hits_path, sep="\t", names=gene_hits_cols)
    bound_gene_ids = set(gene_hits["gene_id"].unique())

    genes_path = os.path.join(PROJECT, "data", "reference", "genes.bed")
    genes_cols = ["chrom", "start", "end", "gene_id", "score", "strand"]
    genes = pd.read_csv(genes_path, sep="\t", names=genes_cols)
    restricted = genes[genes["gene_id"].isin(bound_gene_ids)]

    out_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.bound_genes.bed")
    restricted.sort_values(["chrom", "start"]).to_csv(out_path, sep="\t", header=False, index=False)
    return out_path, len(restricted)


def intersect_clinvar_with_genes(rbp, restricted_genes_bed):
    clinvar_bed = os.path.join(PROJECT, "data", "clinvar.bed")
    out_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_hits.bed")
    cmd = f"bedtools intersect -a {clinvar_bed} -b {restricted_genes_bed} -wa -wb > {out_path}"
    subprocess.run(cmd, shell=True, check=True)
    cols = [
        "v_chrom", "v_start", "v_end", "ref", "alt", "clnsig", "geneinfo",
        "g_chrom", "g_start", "g_end", "gene_id", "score", "strand",
    ]
    hits = pd.read_csv(out_path, sep="\t", names=cols)
    return hits


def build_ref_alt_windows(hits, fasta):
    rows = []
    for _, v in hits.iterrows():
        mid = v.v_start  # v_end == v_start + 1 (SNV), v_start already 0-based
        ws, we = mid - FLANK, mid + FLANK + 1
        ref_seq = fasta[fasta_chrom(v.v_chrom)][ws:we].seq.upper()
        if len(ref_seq) != WINDOW or "N" in ref_seq:
            continue

        offset = mid - ws  # position of the variant within the window
        if ref_seq[offset] != v.ref:
            continue  # ref allele doesn't match genome, skip

        alt_seq = ref_seq[:offset] + v.alt + ref_seq[offset + 1:]

        if v.strand == "-":
            ref_seq = revcomp(ref_seq)
            alt_seq = revcomp(alt_seq)

        rows.append({
            "rbp": None,  # filled by caller
            "chrom": v.v_chrom, "pos": v.v_end, "ref": v.ref, "alt": v.alt,
            "clnsig": v.clnsig, "gene_id": v.gene_id, "strand": v.strand,
            "ref_seq": ref_seq, "alt_seq": alt_seq,
        })
    return pd.DataFrame(rows)


def main():
    build_clinvar_bed()
    build_consequence_table()
    fasta = Fasta(os.path.join(PROJECT, "data", "reference", "Homo_sapiens.GRCh38.dna.primary_assembly.fa"))

    counts = []
    for rbp in RBPS:
        restricted_path, n_genes = restrict_genes_for_rbp(rbp)
        hits = intersect_clinvar_with_genes(rbp, restricted_path)
        hits = hits[hits["clnsig"].isin(PATHOGENIC_LABELS | BENIGN_LABELS)].copy()
        hits["clnsig"] = hits["clnsig"].apply(lambda c: "Pathogenic" if c in PATHOGENIC_LABELS else "Benign")

        windows = build_ref_alt_windows(hits, fasta)
        windows["rbp"] = rbp
        windows = windows.drop_duplicates(subset=["chrom", "pos", "ref", "alt"])

        out_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_windows.csv")
        windows.to_csv(out_path, index=False)

        n_path = (windows.clnsig == "Pathogenic").sum()
        n_ben = (windows.clnsig == "Benign").sum()
        counts.append({"rbp": rbp, "n_genes_bound": n_genes, "n_pathogenic": n_path, "n_benign": n_ben})
        print(rbp, f"genes_bound={n_genes}", f"pathogenic={n_path}", f"benign={n_ben}", f"-> {out_path}")

    pd.DataFrame(counts).to_csv(os.path.join(PROJECT, "data", "clinvar_variant_counts.csv"), index=False)


if __name__ == "__main__":
    main()
