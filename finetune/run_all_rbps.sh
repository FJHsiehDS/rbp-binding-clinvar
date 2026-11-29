#!/bin/bash
# Fine-tune BERT-RBP on the 5 RBPs using upstream's train_and_test.sh.
# Run inside the rbp-project conda env. On macOS also export KMP_DUPLICATE_LIB_OK=TRUE
# (torch + libomp duplicate-init crash).

set -e
cd "$(dirname "$0")/../bert-rbp/scripts"

for RBP in TARDBP FUS RBFOX2 PUM2 IGF2BP1; do
    echo "=== $RBP ==="
    bash train_and_test.sh "$RBP" ../pretrained/DNA_bert_3-0 2>&1 | tee "../sample_dataset/$RBP/train_and_test.log"
done
