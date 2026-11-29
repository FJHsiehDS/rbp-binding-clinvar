# Report: RBP binding prediction and ClinVar variant scoring

## 1. Data

- ENCODE eCLIP peaks, K562, GRCh38, for TARDBP, FUS, RBFOX2, PUM2 and IGF2BP1. Each has rep1, rep2 and an IDR-reproducible peak set.
- Ensembl GRCh38 primary assembly (contigs named `1`, `2`, ... not `chr1`) and the Ensembl GTF.
- ClinVar SNVs with Pathogenic or Benign in CLNSIG: 354,122 variants.

## 2. Preprocessing (`preprocessing/preprocess.ipynb`)

Positives: 101nt windows centered on each reproducible peak, reverse-complemented for minus-strand peaks. I dropped scaffold contigs, windows with N, and windows cut short at contig ends.

Negatives: one per positive, sampled from the same gene body (whole pre-mRNA, since TARDBP, FUS and RBFOX2 bind mostly in introns) and GC-matched. If no match is found within 2% GC, the tolerance widens to 5% and then 10%. Negatives avoid the union of rep1, rep2 and reproducible peaks, so they don't sit on weaker binding sites.

Split by chromosome, the same for all 5 RBPs:
- test: chr1, chr2, chr20
- val: chr13, chr16, chr18, chr19
- train: everything else

Random splits let similar sequences end up in both train and test, which inflates scores. Holding out whole chromosomes avoids that. Using the same chromosomes for every protein follows ENCODE-DREAM, which held out the same chromosomes for every TF.

Pooled over all RBPs the split is 64/16/20, but individual RBPs vary:

| RBP | train | val | test |
|---|---|---|---|
| TARDBP | 5819 (63.6%) | 1637 (17.9%) | 1696 (18.5%) |
| FUS | 4921 (55.7%) | 2503 (28.3%) | 1405 (15.9%) |
| RBFOX2 | 4291 (61.2%) | 1422 (20.3%) | 1301 (18.5%) |
| PUM2 | 7166 (66.8%) | 1107 (10.3%) | 2450 (22.8%) |
| IGF2BP1 | 7886 (69.3%) | 1046 (9.2%) | 2452 (21.5%) |

I could have forced equal ratios by subsampling, but for PUM2 and IGF2BP1 that would throw away 35 to 47% of the training data. Every test set still has over 1300 examples, so I left it. SpanSeq (similarity-based splitting) would be a better option for future work.

Leakage check (`preprocessing/check_leakage.py`): even with whole chromosomes held out, near-identical sequences can sit on different chromosomes. With MMseqs2 at 95% identity, at most 0.11% of any RBP's sequences have a match in another split. Most of those matches are Alu fragments. That's too small to matter, so I didn't re-split.

Checks on the final datasets: no chromosome in more than one split, no duplicate sequences, and positive/negative GC distributions overlap.

Output formats: BERT-RBP gets 3-mer tokenized DNA in tsv files. RNA-FM gets raw RNA strings in csv files (exported, not trained). A one-hot npz for a CNN baseline is also written, but I didn't use it.

<!-- your words: anything you tried here that didn't work, or why you made these choices -->

## 3. Fine-tuning BERT-RBP

I trained one model per RBP, starting from DNABERT3 (the [Hugging Face copy](https://huggingface.co/zhihan1996/DNA_bert_3); the original Google Drive link is dead). I used the upstream `train_and_test.sh` with its default settings.

Two problems with the upstream code:
1. `run_finetune.py` reads a `global_step` from the end of the model directory name (`split("-")[-1]`), so it crashed on a directory called `DNA_bert_3`. Renaming the directory to `DNA_bert_3-0` fixed it.
2. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, which can't load the cached feature files. I passed `weights_only=False` at the 3 call sites. These files are generated locally, so this is safe.

I found both by running the full pipeline on a 20-row subset before the real run.

Test results:

| RBP | AUROC | AUPRC | F1 | MCC | Precision | Recall | Acc | n_test |
|---|---|---|---|---|---|---|---|---|
| TARDBP | 0.986 | 0.987 | 0.952 | 0.905 | 0.963 | 0.941 | 0.952 | 1696 |
| PUM2 | 0.953 | 0.951 | 0.895 | 0.793 | 0.913 | 0.876 | 0.896 | 2447 |
| RBFOX2 | 0.871 | 0.873 | 0.786 | 0.593 | 0.825 | 0.750 | 0.795 | 1303 |
| IGF2BP1 | 0.857 | 0.851 | 0.691 | 0.504 | 0.849 | 0.583 | 0.739 | 2452 |
| FUS | 0.844 | 0.805 | 0.770 | 0.545 | 0.784 | 0.756 | 0.772 | 1406 |

`results/bert_rbp_results.ipynb` checks AUROC three ways: recomputed from the raw predictions, from `summarize_results.py`, and from upstream's `eval_results.txt`. All three agree.

IGF2BP1 has low recall (0.58) for its AUROC. The model ranks well, but the 0.5 threshold is off for this protein.

## 4. ClinVar analysis

Idea: for each SNV, compute `delta = P(bind | alt) - P(bind | ref)` with the fine-tuned model. If disrupting binding causes disease, pathogenic variants should have larger |delta|. The models never see clinical labels, so this is purely an exploratory check.

Labels: Pathogenic = Pathogenic, Pathogenic/Likely_pathogenic, or Pathogenic,_low_penetrance. Benign = Benign or Benign/Likely_benign. Uncertain, conflicting and other categories are dropped. Using exact Pathogenic/Benign instead changes AUROCs by about 0.01 to 0.04, and the pattern stays the same.

Steps: `clinvar/prep.py`, then `finetune/score_clinvar.py`, then `clinvar/peak_groups.py`, then `results/clinvar_results.ipynb` (steps 4.1 to 4.4), then `clinvar/conservation.py` (step 4.5).

### 4.1 All variants in bound genes

| RBP | n | AUROC | AUPRC |
|---|---|---|---|
| TARDBP | 58141 | 0.472 | 0.272 |
| FUS | 30493 | 0.522 | 0.293 |
| RBFOX2 | 42157 | 0.505 | 0.266 |
| PUM2 | 74089 | 0.537 | 0.347 |
| IGF2BP1 | 47481 | 0.579 | 0.400 |

Close to chance.

### 4.2 Distance to peak

The model sees ±50nt, so I split variants into three groups: inside a peak, within 50nt of a peak, and the rest. If most variants were just irrelevant background, the peak group should do best. It didn't. For most RBPs the background group scored the same or higher, so dilution doesn't explain the null result.

One bug here: `exclusion.bed` had scaffold contigs that aren't in the Ensembl genome file, and `bedtools slop` silently dropped every line after the first one it hit. Filtering to canonical chromosomes first fixed it.

### 4.3 Non-coding variants only

For TARDBP, about 85% of pathogenic variants are missense, nonsense or splice-site. Those break the protein directly and have nothing to do with RBP binding. I kept only intron, UTR and non-coding transcript variants. I also excluded splice donor/acceptor variants, since they act through the spliceosome.

| RBP | all variants | non-coding |
|---|---|---|
| TARDBP | 0.472 | 0.445 |
| RBFOX2 | 0.505 | 0.502 |
| FUS | 0.522 | 0.535 |
| PUM2 | 0.537 | 0.591 |
| IGF2BP1 | 0.579 | 0.627 |

### 4.4 Non-coding and near a peak

| RBP | n | AUROC |
|---|---|---|
| IGF2BP1 | 4205 | 0.606 |
| RBFOX2 | 4765 | 0.503 |
| FUS | 2682 | 0.497 |
| PUM2 | 3088 | 0.531 |
| TARDBP | 1581 | 0.440 |

### 4.5 Controlling for conservation

The obvious alternative explanation is that delta just tracks conservation: conserved positions are more often pathogenic, and a sequence model might pick up on that. I got phyloP100way scores for each variant (streamed from UCSC with pyBigWig) and fit `pathogenic ~ conservation + |delta|` on the 4.4 set. Both features are standardized, and the delta coefficient gets a 200-resample bootstrap CI.

| RBP | conservation-only AUROC | delta coef | 95% CI |
|---|---|---|---|
| IGF2BP1 | 0.903 | +0.178 | [0.089, 0.269] |
| FUS | 0.889 | +0.117 | [0.026, 0.219] |
| RBFOX2 | 0.914 | +0.028 | [-0.077, 0.118] |
| PUM2 | 0.893 | +0.019 | [-0.085, 0.099] |
| TARDBP | 0.927 | -0.213 | [-0.663, -0.028] |

Conservation alone is a much better predictor than delta for every RBP. After controlling for it:
- IGF2BP1's delta still adds information, and FUS's adds a little.
- PUM2's signal from 4.3 and 4.4 goes away.
- TARDBP has the wrong sign, probably noise from the small pathogenic count (n=284).

<!-- your words: what you make of the IGF2BP1 vs PUM2 difference -->

## 5. Limitations

- RNA-FM wasn't fine-tuned, so there's no architecture comparison on my side.
- TARDBP and RBFOX2 need a test that includes splice-site variants.
- The final sets are small (1.6k to 4.8k variants per RBP), so the IGF2BP1 result needs replication on independent data.
- I didn't control for other proteins whose binding sites overlap these peaks.
- A bootstrap CI on a logistic regression coefficient is a rough significance test.
- ClinVar labels are clinical, not mechanistic. This shows correlation, not cause.
