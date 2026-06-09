#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi_prism.classifier import fit_predict
from pi_prism.features import build_projection_features
from pi_prism.io_utils import ensure_dir, should_skip, write_csv, write_json
from pi_prism.metrics import binary_metrics
from pi_prism.prompt_utils import parse_id_list
from pi_prism.subspace import compute_invariant_subspace


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate PI-PRISM on unseen prompt templates.")
    parser.add_argument("--model_path", default="/home/nlp/Models/LLaMA2-7B-Chat")
    parser.add_argument("--data_root", default=str(ROOT / "data/true_false"))
    parser.add_argument("--domains", default="animals,cities,companies,elements,facts,inventions")
    parser.add_argument("--prompt_file", default=str(ROOT / "configs/pi_prism_prompts.json"))
    parser.add_argument("--train_prompt_ids", default="0,1,2,3,4")
    parser.add_argument("--test_prompt_ids", default="5,6,7,8,9")
    parser.add_argument("--output_root", default=str(ROOT / "outputs/pi_prism_prompt_robustness"))
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--score_mode", default="salience_x_invariance", choices=["salience", "invariance", "salience_x_invariance"])
    parser.add_argument("--prompt_pool", default="average", choices=["average", "first", "concat"])
    parser.add_argument("--classifier", default="logistic_regression", choices=["logistic_regression", "linear_svm"])
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def data_file(data_root: Path, domain: str) -> Path:
    for suffix in (".json", ".jsonl"):
        path = data_root / f"{domain}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Missing data file for {domain} in {data_root}")


def run(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def ensure_hidden(args: argparse.Namespace, domain: str) -> Path:
    output_root = Path(args.output_root)
    hidden_dir = output_root / "hidden" / domain
    hidden_file = hidden_dir / "hidden_states.pt"
    if hidden_file.exists() and not args.overwrite:
        print(f"Skip existing file: {hidden_file}")
        return hidden_file
    run(
        [
            sys.executable,
            "scripts/pi_prism/01_extract_multi_prompt_hidden.py",
            "--model_path",
            args.model_path,
            "--data_file",
            str(data_file(Path(args.data_root), domain)),
            "--prompt_file",
            args.prompt_file,
            "--output_dir",
            str(hidden_dir),
            "--max_samples",
            str(args.max_samples),
            "--batch_size",
            str(args.batch_size),
            "--device",
            args.device,
            "--dtype",
            args.dtype,
        ]
        + (["--overwrite"] if args.overwrite else [])
    )
    return hidden_file


def main() -> None:
    args = parse_args()
    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    output_root = Path(args.output_root)
    train_prompt_ids = parse_id_list(args.train_prompt_ids)
    test_prompt_ids = parse_id_list(args.test_prompt_ids)

    for domain in domains:
        ensure_hidden(args, domain)

    for train_domain in domains:
        subspace_dir = ensure_dir(output_root / "subspace_train_prompts" / train_domain)
        subspace_file = subspace_dir / "subspace.pt"
        if should_skip(subspace_file, args.overwrite):
            subspace = torch.load(subspace_file, map_location="cpu")
        else:
            train_hidden = torch.load(output_root / "hidden" / train_domain / "hidden_states.pt", map_location="cpu")
            subspace = compute_invariant_subspace(
                hidden_states=train_hidden["hidden_states"][:, train_prompt_ids, :, :],
                labels=train_hidden["labels"],
                top_k=args.top_k,
                score_mode=args.score_mode,
                skip_embedding_layer=True,
            )
            subspace["train_prompt_ids"] = train_prompt_ids
            subspace["test_prompt_ids"] = test_prompt_ids
            torch.save(subspace, subspace_file)
            write_json(
                {
                    "top_k": args.top_k,
                    "score_mode": args.score_mode,
                    "top_layers": subspace["top_layers"],
                    "train_prompt_ids": train_prompt_ids,
                    "test_prompt_ids": test_prompt_ids,
                },
                subspace_dir / "summary.json",
            )

        train_hidden = torch.load(output_root / "hidden" / train_domain / "hidden_states.pt", map_location="cpu")
        train_features = build_projection_features(
            train_hidden["hidden_states"],
            subspace["directions"],
            subspace["top_layers"],
            use_top_k=args.top_k,
            prompt_pool=args.prompt_pool,
            prompt_ids=train_prompt_ids,
        )

        for prompt_split, prompt_ids in (("seen_prompts", train_prompt_ids), ("unseen_prompts", test_prompt_ids)):
            split_rows = []
            for test_domain in domains:
                if test_domain == train_domain:
                    continue
                test_hidden = torch.load(output_root / "hidden" / test_domain / "hidden_states.pt", map_location="cpu")
                test_features = build_projection_features(
                    test_hidden["hidden_states"],
                    subspace["directions"],
                    subspace["top_layers"],
                    use_top_k=args.top_k,
                    prompt_pool=args.prompt_pool,
                    prompt_ids=prompt_ids,
                )
                _, pred = fit_predict(train_features, train_hidden["labels"], test_features, args.classifier)
                result = {
                    "train_domain": train_domain,
                    "test_domain": test_domain,
                    "prompt_split": prompt_split,
                    "prompt_ids": prompt_ids,
                    "classifier": args.classifier,
                    "top_layers": subspace["top_layers"],
                    "feature_dim": int(train_features.shape[1]),
                    "score_mode": args.score_mode,
                    "prompt_pool": args.prompt_pool,
                    **binary_metrics(test_hidden["labels"].numpy(), pred),
                }
                write_json(result, output_root / "results" / prompt_split / f"{train_domain}_to_{test_domain}.json")
                split_rows.append(result)
            if split_rows:
                write_csv(
                    split_rows,
                    output_root / "tables" / f"{train_domain}_{prompt_split}.csv",
                    ["train_domain", "test_domain", "prompt_split", "accuracy", "precision", "recall", "f1", "feature_dim"],
                )
    print(f"Saved prompt robustness outputs under {output_root}")


if __name__ == "__main__":
    main()
