#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi_prism.io_utils import ensure_dir, should_skip, write_csv, write_json
from pi_prism.subspace import compute_invariant_subspace


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.lower() in {"true", "1", "yes", "y"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute prompt-invariant truthfulness directions.")
    parser.add_argument("--hidden_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--score_mode", default="salience_x_invariance", choices=["salience", "invariance", "salience_x_invariance"])
    parser.add_argument("--skip_embedding_layer", type=str2bool, default=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    output_file = output_dir / "subspace.pt"
    if should_skip(output_file, args.overwrite):
        return

    payload = torch.load(args.hidden_file, map_location="cpu")
    result = compute_invariant_subspace(
        hidden_states=payload["hidden_states"],
        labels=payload["labels"],
        top_k=args.top_k,
        score_mode=args.score_mode,
        skip_embedding_layer=args.skip_embedding_layer,
    )
    result["prompts"] = payload.get("prompts", [])
    torch.save(result, output_file)

    rows = []
    selected = set(result["top_layers"])
    for layer in range(len(result["scores"])):
        rows.append(
            {
                "layer": layer,
                "R_bar": float(result["R_bar"][layer]),
                "I": float(result["I"][layer]),
                "score": float(result["scores"][layer]),
                "selected": int(layer in selected),
            }
        )
    write_csv(rows, output_dir / "layer_scores.csv", ["layer", "R_bar", "I", "score", "selected"])
    best_layer = int(result["top_layers"][0])
    write_json(
        {
            "top_k": args.top_k,
            "score_mode": args.score_mode,
            "top_layers": result["top_layers"],
            "best_layer": best_layer,
            "best_score": float(result["scores"][best_layer]),
        },
        output_dir / "summary.json",
    )
    print(f"Saved subspace: {output_file} top_layers={result['top_layers']}")


if __name__ == "__main__":
    main()
