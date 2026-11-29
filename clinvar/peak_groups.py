import os
import subprocess

import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RBPS = ["TARDBP", "FUS", "RBFOX2", "PUM2", "IGF2BP1"]
NEAR_PEAK_FLANK = 50  # same as the model's window radius (101nt = +-50)
CANONICAL_CHROMS = {f"chr{i}" for i in range(1, 23)} | {"chrX", "chrY"}


def build_genome_file():
    fai_path = os.path.join(PROJECT, "data", "reference", "Homo_sapiens.GRCh38.dna.primary_assembly.fa.fai")
    out_path = os.path.join(PROJECT, "data", "reference", "genome_chr.txt")
    df = pd.read_csv(fai_path, sep="\t", header=None, usecols=[0, 1], names=["chrom", "length"])
    df["chrom"] = "chr" + df["chrom"].astype(str)
    df.to_csv(out_path, sep="\t", header=False, index=False)
    return out_path


def build_near_peak_bed(rbp, genome_file):
    peaks_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.exclusion.bed")

    # exclusion.bed still has scaffold contigs (chr11_KI270721v1_random etc.) that aren't in
    # the Ensembl genome file, and bedtools slop silently drops everything after the first one.
    peaks = pd.read_csv(peaks_path, sep="\t", header=None, names=["chrom", "start", "end"])
    peaks = peaks[peaks["chrom"].isin(CANONICAL_CHROMS)]
    canonical_peaks_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.exclusion_canonical.bed")
    peaks.sort_values(["chrom", "start"]).to_csv(canonical_peaks_path, sep="\t", header=False, index=False)

    out_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.near_peak.bed")
    cmd = (
        f"bedtools slop -i {canonical_peaks_path} -g {genome_file} -b {NEAR_PEAK_FLANK} "
        f"| bedtools sort -i - -g {genome_file} | bedtools merge -i - > {out_path}"
    )
    subprocess.run(cmd, shell=True, check=True)
    return {"peak": canonical_peaks_path, "near_peak": out_path}


def tag_groups(rbp, group_beds):
    scored_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_scored.csv")
    scored = pd.read_csv(scored_path)

    variant_bed_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_scored_variants.bed")
    scored[["chrom", "pos"]].assign(start=scored["pos"] - 1).rename(columns={"pos": "end"})[
        ["chrom", "start", "end"]
    ].to_csv(variant_bed_path, sep="\t", header=False, index=False)

    for group_name, bed_path in group_beds.items():
        hits_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.hits_{group_name}.bed")
        cmd = f"bedtools intersect -a {variant_bed_path} -b {bed_path} -u > {hits_path}"
        subprocess.run(cmd, shell=True, check=True)
        hit_positions = set()
        if os.path.getsize(hits_path) > 0:
            hits = pd.read_csv(hits_path, sep="\t", header=None, names=["chrom", "start", "end"])
            hit_positions = set(zip(hits.chrom, hits.end))
        scored[f"in_{group_name}"] = scored.apply(lambda r: (r.chrom, r.pos) in hit_positions, axis=1)

    out_path = os.path.join(PROJECT, "data", "eclips", rbp, f"{rbp}.clinvar_scored_grouped.csv")
    scored.to_csv(out_path, index=False)
    print(rbp, {g: int(scored[f"in_{g}"].sum()) for g in group_beds}, "of", len(scored), "total (whole-gene)")
    return scored


def main():
    genome_file = build_genome_file()
    for rbp in RBPS:
        group_beds = build_near_peak_bed(rbp, genome_file)
        tag_groups(rbp, group_beds)


if __name__ == "__main__":
    main()
