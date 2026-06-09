#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi_prism.classifier import fit_predict
from pi_prism.io_utils import ensure_dir, should_skip, write_json
from pi_prism.metrics import binary_metrics


def infer_domain(path: str | Path) -> str:
    parts = Path(path).parts
    if len(parts) >= 2 and parts[-1] == "features.pt":
        return parts[-2]
    return Path(path).stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate PI-PRISM projection classifier.")
    parser.add_argument("--train_feature", required=True)
    parser.add_argument("--test_feature", required=True)
    parser.add_argument("--classifier", default="logistic_regression", choices=["logistic_regression", "linear_svm"])
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_file = Path(args.output_file)
    ensure_dir(output_file.parent)
    if should_skip(output_file, args.overwrite):
        return

    train = torch.load(args.train_feature, map_location="cpu")
    test = torch.load(args.test_feature, map_location="cpu")
    _, y_pred = fit_predict(train["features"], train["labels"], test["features"], args.classifier)
    metrics = binary_metrics(test["labels"].numpy(), y_pred)
    result = {
        "train_domain": infer_domain(args.train_feature),
        "test_domain": infer_domain(args.test_feature),
        "classifier": args.classifier,
        "top_layers": train.get("top_layers", []),
        "feature_dim": int(train.get("feature_dim", train["features"].shape[1])),
        "score_mode": train.get("score_mode"),
        "prompt_pool": train.get("prompt_pool"),
        **metrics,
    }
    write_json(result, output_file)
    print(f"Saved result: {output_file} accuracy={result['accuracy']:.4f}")


if __name__ == "__main__":
    main()
