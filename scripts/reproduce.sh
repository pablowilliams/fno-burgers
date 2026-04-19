#!/usr/bin/env bash
# One-click end-to-end reproduction. Runs in ~10-12 minutes on a 4-thread CPU.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "==> generating dataset"
python3 -m src.data.generate_dataset

echo "==> training FNO"
python3 -m src.training.train --model fno --epochs 80

echo "==> training MLP"
python3 -m src.training.train --model mlp --epochs 80

echo "==> training CNN"
python3 -m src.training.train --model cnn --epochs 80

echo "==> modes ablation"
python3 -m src.training.ablation --mode modes --epochs 50

echo "==> seed ablation"
python3 -m src.training.ablation --mode seeds --epochs 50

echo "==> evaluation"
python3 -m src.evaluation.evaluate

echo "==> figures"
python3 -m src.figures.make_figures

echo "==> PDF report"
python3 report/build_report.py

echo
echo "Done. Open report/FNO_Burgers_Report.pdf"
