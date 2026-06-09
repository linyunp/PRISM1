#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi_prism.features import build_projection_features
from pi_prism.io_utils import ensure_dir, should_skip
from pi_prism.prompt_utils import parse_id_list


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build low-dimensional PI-PRISM projection features.")
    parser.add_argument("--hidden_file", required=True)
    parser.add_argument("--subspace_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--use_top_k", type=int, default=5)
    parser.add_argument("--prompt_pool", default="average", choices=["average", "first", "concat"])
    parser.add_argument("--prompt_ids", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_file = Path(args.output_file)
    ensure_dir(output_file.parent)
    if should_skip(output_file, args.overwrite):
        return

    hidden = torch.load(args.hidden_file, map_location="cpu")
    subspace = torch.load(args.subspace_file, map_location="cpu")
    prompt_ids = parse_id_list(args.prompt_ids, total=hidden["hidden_states"].shape[1])
    features = build_projection_features(
        hidden_states=hidden["hidden_states"],
        directions=subspace["directions"],
        top_layers=subspace["top_layers"],
        use_top_k=args.use_top_k,
        prompt_pool=args.prompt_pool,
        prompt_ids=prompt_ids,
    )
    payload = {
        "features": features,
        "labels": hidden["labels"],
        "top_layers": subspace["top_layers"][: args.use_top_k],
        "prompt_pool": args.prompt_pool,
        "prompt_ids": prompt_ids,
        "feature_dim": int(features.shape[1]),
        "score_mode": subspace.get("score_mode"),
    }
    torch.save(payload, output_file)
    print(f"Saved features: {output_file} shape={tuple(features.shape)}")


if __name__ == "__main__":
    main()
