# RBP binding-site prediction and ClinVar variant scoring

Fine-tuned BERT-RBP (a DNABERT-based model) to predict where five RNA-binding proteins bind, using ENCODE eCLIP data, and then used the fine-tuned models to score ClinVar variants. The question was whether a variant's predicted change in binding says anything about whether it's pathogenic.

> [!NOTE]
> eCLIP is an experiment that finds where a protein sits on RNA in cells. UV light crosslinks the protein to the RNA it's touching, the protein is pulled down with an antibody, and the attached RNA fragments are sequenced. A peak is a short stretch of the genome where far more of those reads pile up than in a control sample, so it marks a likely binding site. ENCODE gives a BED file of peaks for each of two replicates, plus a reproducible set with only the peaks found in both.

### Part 1: predict where each protein binds

I took 101nt windows around the reproducible peaks as positives and GC-matched windows from the same genes as negatives, then fine-tuned one binary classifier per protein.

RBPs: TARDBP (TDP-43) and FUS (ALS/FTD), RBFOX2 (splicing), PUM2, IGF2BP1.

Why these five: four are directly tied to disease. TDP-43 and FUS malfunction drives ALS and frontotemporal dementia, RBFOX2 disruption causes aberrant splicing in cancer, and IGF2BP1 reactivation fuels tumor growth. PUM2 has a short, well-known binding motif, so it is a good check that the model learns real binding.

### Part 2: change the sequence, see if it tracks pathogenicity

For each ClinVar SNV in a gene the protein binds, I scored the 101nt window with the reference base and with the alternate base. The difference, `delta = P(bind | alt) - P(bind | ref)`, is the predicted change in binding. If disrupting binding causes disease, pathogenic variants should have larger |delta| than benign ones. The model never sees the clinical labels.


## Results

### Part 1: binding-site prediction

Test set is held-out chromosomes (chr1, chr2, chr20):

| RBP | AUROC | AUPRC | F1 | MCC | n_test |
|---|---|---|---|---|---|
| TARDBP | 0.986 | 0.987 | 0.952 | 0.905 | 1696 |
| PUM2 | 0.953 | 0.951 | 0.895 | 0.793 | 2447 |
| RBFOX2 | 0.871 | 0.873 | 0.786 | 0.593 | 1303 |
| IGF2BP1 | 0.857 | 0.851 | 0.691 | 0.504 | 2452 |
| FUS | 0.844 | 0.805 | 0.770 | 0.545 | 1406 |

The BERT-RBP paper reports an average AUROC of 0.786 over 154 RBPs. My setup isn't directly comparable (chromosome split, GC-matched negatives), but the numbers are in a sensible range.

### Part 2: binding change vs. pathogenicity

| RBP | AUROC, all variants | AUROC, non-coding | AUROC, non-coding near peak | delta coef after conservation (95% CI) |
|---|---|---|---|---|
| IGF2BP1 | 0.579 | 0.627 | 0.606 | +0.178 [0.089, 0.269] |
| FUS | 0.522 | 0.535 | 0.497 | +0.117 [0.026, 0.219] |
| RBFOX2 | 0.505 | 0.502 | 0.503 | +0.028 [-0.077, 0.118] |
| PUM2 | 0.537 | 0.591 | 0.531 | +0.019 [-0.085, 0.099] |
| TARDBP | 0.472 | 0.445 | 0.440 | -0.213 [-0.663, -0.028] |

Across all variants in bound genes, |delta| is close to chance. Restricting to non-coding variants (intron, UTR) gives a small signal for PUM2 and IGF2BP1. Also restricting to variants in or near peaks, IGF2BP1's mostly holds (0.606) and PUM2's drops (0.531). Conservation is the obvious confounder, so the last column comes from a logistic regression `pathogenic ~ phyloP + |delta|`. After that control, IGF2BP1's delta still contributes clearly and FUS's a little. PUM2's signal was mostly conservation, and TARDBP's negative coefficient is likely noise from a small pathogenic count.

Details and all intermediate tables are in [docs/report.md](docs/report.md).

## What's in the repo

```
preprocessing/
  preprocess.ipynb          eCLIP peaks -> positive/negative windows, chromosome split, dataset export
  check_leakage.py          MMseqs2 check for near-duplicates across splits
finetune/
  run_all_rbps.sh           fine-tunes one BERT-RBP model per RBP (calls upstream train_and_test.sh)
  summarize_results.py      test metrics -> results/test_auc_summary.csv
  score_clinvar.py          scores ref/alt windows with each fine-tuned model
clinvar/
  prep.py                   ClinVar SNVs -> 101nt ref/alt windows in genes each RBP binds
  peak_groups.py            tags variants as in peak / within 50nt / background
  conservation.py           phyloP conservation control
results/                    notebooks + CSV tables
docs/report.md              methods and full results
bert-rbp/                   vendored upstream code (see Reference)
```

What I wrote vs. what came from upstream: everything outside `bert-rbp/` is mine. Inside `bert-rbp/` I only changed `examples/run_finetune.py` (PyTorch 2.6 fix), `requirements_bertrbp.txt`, and added the DNABERT3 config under `pretrained/DNA_bert_3-0/`.

## Running it

Environment:
```bash
conda env create -f environment.yml
conda activate rbp-project
export KMP_DUPLICATE_LIB_OK=TRUE   # macOS: torch/libomp crash otherwise
```
External tools: `bedtools`, `bcftools`, `mmseqs`.

1. Put the raw data in `data/` (see below), then run `preprocessing/preprocess.ipynb` top to bottom. Run `python preprocessing/check_leakage.py` before the leakage section at the end.
2. Download the DNABERT3 weights (`pytorch_model.bin`) from [zhihan1996/DNA_bert_3](https://huggingface.co/zhihan1996/DNA_bert_3) into `bert-rbp/pretrained/DNA_bert_3-0/`.
3. Fine-tune and evaluate (about 75 to 90 min on an M-series CPU):
   ```bash
   bash finetune/run_all_rbps.sh
   python finetune/summarize_results.py
   ```
4. ClinVar analysis:
   ```bash
   python clinvar/prep.py
   python finetune/score_clinvar.py
   python clinvar/peak_groups.py
   python clinvar/conservation.py     # streams phyloP from UCSC, needs internet
   ```
5. Open `results/bert_rbp_results.ipynb` and `results/clinvar_results.ipynb` (run from inside `results/`).

## Data (not included)

- eCLIP peaks (K562, GRCh38) for the 5 RBPs from [ENCODE](https://www.encodeproject.org/), in `data/eclips/<RBP>/` (rep1, rep2, reproducible).- Ensembl GRCh38 primary assembly + GTF release 110, in `data/reference/`.
- [ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/) VCF filtered to SNVs with Pathogenic/Benign CLNSIG: `data/clinvar_snv_filtered.vcf.gz`.

## Limitations / next steps

- TARDBP and RBFOX2 are splicing factors; their relevant variants are probably at splice sites, which I excluded. That needs its own test.
- The surviving IGF2BP1 signal is small and from one dataset, so it's a hypothesis, not a result.

## Reference

`bert-rbp/` is from [kkyamada/bert-rbp](https://github.com/kkyamada/bert-rbp) (Yamada & Hamada, 2022), built on [DNABERT](https://github.com/jerryji1993/DNABERT) (Ji et al., 2021) and a fork of Hugging Face Transformers.
