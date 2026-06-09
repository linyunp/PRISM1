from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompt_utils import render_prompt


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def load_model_and_tokenizer(model_path: str | Path, device: str = "cuda", dtype: str = "float16"):
    torch_dtype = dtype_from_name(dtype)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        )
        model.to(device)
    model.eval()
    return model, tokenizer


def model_input_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def extract_multi_prompt_hidden_states(
    model,
    tokenizer,
    statements: list[str],
    prompts: list[str],
    batch_size: int = 1,
) -> torch.Tensor:
    batches = []
    input_device = model_input_device(model)
    tokenizer_kwargs = {"return_tensors": "pt", "padding": True}
    model_max_length = getattr(tokenizer, "model_max_length", None)
    if isinstance(model_max_length, int) and model_max_length < 10**12:
        tokenizer_kwargs.update({"truncation": True, "max_length": model_max_length})
    for start in tqdm(range(0, len(statements), batch_size), desc="extract hidden states"):
        batch_statements = statements[start : start + batch_size]
        prompt_batches = []
        for template in prompts:
            texts = [render_prompt(template, statement) for statement in batch_statements]
            inputs = tokenizer(texts, **tokenizer_kwargs)
            inputs = {k: v.to(input_device) for k, v in inputs.items()}
            last_indices = inputs["attention_mask"].sum(dim=1) - 1
            with torch.inference_mode():
                outputs = model(**inputs, output_hidden_states=True)
            layers = []
            for layer_hidden in outputs.hidden_states:
                rows = layer_hidden[torch.arange(layer_hidden.shape[0], device=layer_hidden.device), last_indices]
                layers.append(rows.detach().float().cpu())
            prompt_batches.append(torch.stack(layers, dim=1))
        batches.append(torch.stack(prompt_batches, dim=1))
    return torch.cat(batches, dim=0)

