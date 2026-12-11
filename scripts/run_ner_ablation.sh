#!/usr/bin/env bash
# Sequential NER runs on data/processed/ner/v2 (main + ablations, 3 seeds) (4 GB GPU: one at a time). Outputs go to experiments/ner/<name>_s<seed>.
set -u
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
COMMON="--train data/processed/ner/v2/train.json --test data/processed/ner/v2/test.json --test-real data/processed/ner/v2/test_real.json --model vinai/phobert-base --batch 8 --epochs 20 --patience 5"
run() { name=$1; seed=$2; shift 2
  out=experiments/ner/v2_${name}_s${seed}
  [ -f "$out/test_real_metrics.json" ] && { echo "skip $out"; return; }
  echo "START $out $(date +%T)"
  .venv/Scripts/python -m ner.train $COMMON --seed "$seed" --out "$out" "$@" > "$out.stdout.log" 2>&1 \
    && echo "DONE $out $(date +%T)" || echo "FAIL $out $(date +%T)"
}
run phobert_crf 42
run phobert_nocrf 42 --no-crf
run phobert_nosec 42 --no-section
run phobert_crf 1
run phobert_nocrf 1 --no-crf
run phobert_nosec 1 --no-section
run phobert_crf 2
run phobert_nocrf 2 --no-crf
run phobert_nosec 2 --no-section
