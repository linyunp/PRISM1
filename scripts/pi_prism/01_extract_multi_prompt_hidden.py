#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from pi_prism.data_utils import load_examples
from pi_prism.hidden_utils import extract_multi_prompt_hidden_states, load_model_and_tokenizer
from pi_prism.io_utils import ensure_dir, should_skip, write_json
from pi_prism.prompt_utils import load_prompts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract [N, P, L, D] PI-PRISM hidden states.")
    parser.add_argument("--model_path", default="/home/nlp/Models/LLaMA2-7B-Chat")
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--prompt_file", default=str(ROOT / "configs/pi_prism_prompts.json"))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_samples", type=int, default=-1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--label_flip", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    output_file = output_dir / "hidden_states.pt"
    if should_skip(output_file, args.overwrite):
        return

    prompts = load_prompts(args.prompt_file)
    statements, labels = load_examples(args.data_file, max_samples=args.max_samples, label_flip=args.label_flip)
    model, tokenizer = load_model_and_tokenizer(args.model_path, device=args.device, dtype=args.dtype)
    hidden_states = extract_multi_prompt_hidden_states(
        model=model,
        tokenizer=tokenizer,
        statements=statements,
        prompts=prompts,
        batch_size=args.batch_size,
    )
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    torch.save(
        {
            "hidden_states": hidden_states.to(torch.float16 if args.dtype in {"float16", "fp16"} else torch.float32),
            "labels": labels_tensor,
            "statements": statements,
            "prompts": prompts,
        },
        output_file,
    )
    write_json(
        {
            "model_path": args.model_path,
            "data_file": args.data_file,
            "num_samples": int(hidden_states.shape[0]),
            "num_prompts": int(hidden_states.shape[1]),
            "num_layers": int(hidden_states.shape[2]),
            "hidden_dim": int(hidden_states.shape[3]),
            "dtype": args.dtype,
        },
        output_dir / "meta.json",
    )
    print(f"Saved hidden states: {output_file} shape={tuple(hidden_states.shape)}")


if __name__ == "__main__":
    main()
