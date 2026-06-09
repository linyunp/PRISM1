from __future__ import annotations

from pathlib import Path

from .io_utils import read_json


def render_prompt(template: str, statement: str) -> str:
    return template.replace("[statement]", statement)


def load_prompts(prompt_file: str | Path) -> list[str]:
    prompts = read_json(prompt_file)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Prompt file must contain a non-empty JSON list.")
    for idx, prompt in enumerate(prompts):
        if not isinstance(prompt, str) or "[statement]" not in prompt:
            raise ValueError(f"Prompt {idx} must be a string containing [statement].")
    return prompts


def parse_id_list(value: str | None, total: int | None = None) -> list[int] | None:
    if value is None or value == "":
        return None
    ids = [int(x.strip()) for x in value.split(",") if x.strip() != ""]
    if total is not None:
        bad = [i for i in ids if i < 0 or i >= total]
        if bad:
            raise ValueError(f"Prompt ids out of range: {bad}")
    return ids

