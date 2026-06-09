#!/usr/bin/env python
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PI-PRISM leave-one-domain cross-domain experiments.")
    parser.add_argument("--model_path", default="/home/nlp/Models/LLaMA2-7B-Chat")
    parser.add_argument("--data_root", default=str(ROOT / "data/true_false"))
    parser.add_argument("--domains", default="animals,cities,companies,elements,facts,inventions")
    parser.add_argument("--prompt_file", default=str(ROOT / "configs/pi_prism_prompts.json"))
    parser.add_argument("--output_root", default=str(ROOT / "outputs/pi_prism"))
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


def main() -> None:
    args = parse_args()
    domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    py = sys.executable

    for train_domain in domains:
        train_hidden_dir = output_root / "hidden" / train_domain
        run(
            [
                py,
                "scripts/pi_prism/01_extract_multi_prompt_hidden.py",
                "--model_path",
                args.model_path,
                "--data_file",
                str(data_file(data_root, train_domain)),
                "--prompt_file",
                args.prompt_file,
                "--output_dir",
                str(train_hidden_dir),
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

        subspace_dir = output_root / "subspace" / train_domain
        run(
            [
                py,
                "scripts/pi_prism/02_compute_invariant_subspace.py",
                "--hidden_file",
                str(train_hidden_dir / "hidden_states.pt"),
                "--output_dir",
                str(subspace_dir),
                "--top_k",
                str(args.top_k),
                "--score_mode",
                args.score_mode,
                "--skip_embedding_layer",
                "true",
            ]
            + (["--overwrite"] if args.overwrite else [])
        )

        train_feature = output_root / "features" / f"{train_domain}_subspace" / train_domain / "features.pt"
        run(
            [
                py,
                "scripts/pi_prism/03_build_projection_features.py",
                "--hidden_file",
                str(train_hidden_dir / "hidden_states.pt"),
                "--subspace_file",
                str(subspace_dir / "subspace.pt"),
                "--output_file",
                str(train_feature),
                "--use_top_k",
                str(args.top_k),
                "--prompt_pool",
                args.prompt_pool,
            ]
            + (["--overwrite"] if args.overwrite else [])
        )

        for test_domain in domains:
            if test_domain == train_domain:
                continue
            test_hidden_dir = output_root / "hidden" / test_domain
            run(
                [
                    py,
                    "scripts/pi_prism/01_extract_multi_prompt_hidden.py",
                    "--model_path",
                    args.model_path,
                    "--data_file",
                    str(data_file(data_root, test_domain)),
                    "--prompt_file",
                    args.prompt_file,
                    "--output_dir",
                    str(test_hidden_dir),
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
            test_feature = output_root / "features" / f"{train_domain}_subspace" / test_domain / "features.pt"
            run(
                [
                    py,
                    "scripts/pi_prism/03_build_projection_features.py",
                    "--hidden_file",
                    str(test_hidden_dir / "hidden_states.pt"),
                    "--subspace_file",
                    str(subspace_dir / "subspace.pt"),
                    "--output_file",
                    str(test_feature),
                    "--use_top_k",
                    str(args.top_k),
                    "--prompt_pool",
                    args.prompt_pool,
                ]
                + (["--overwrite"] if args.overwrite else [])
            )
            run(
                [
                    py,
                    "scripts/pi_prism/04_train_eval_projection_classifier.py",
                    "--train_feature",
                    str(train_feature),
                    "--test_feature",
                    str(test_feature),
                    "--classifier",
                    args.classifier,
                    "--output_file",
                    str(output_root / "results" / f"{train_domain}_to_{test_domain}.json"),
                ]
                + (["--overwrite"] if args.overwrite else [])
            )


if __name__ == "__main__":
    main()
