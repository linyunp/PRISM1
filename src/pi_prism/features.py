from __future__ import annotations

import torch

PROMPT_POOL_MODES = {"average", "first", "concat"}


def build_projection_features(
    hidden_states: torch.Tensor,
    directions: torch.Tensor,
    top_layers: list[int],
    use_top_k: int | None = None,
    prompt_pool: str = "average",
    prompt_ids: list[int] | None = None,
) -> torch.Tensor:
    if prompt_pool not in PROMPT_POOL_MODES:
        raise ValueError(f"prompt_pool must be one of {sorted(PROMPT_POOL_MODES)}.")
    if hidden_states.ndim != 4:
        raise ValueError("hidden_states must have shape [N, P, L, D].")

    selected_layers = top_layers if use_top_k is None else top_layers[:use_top_k]
    if not selected_layers:
        raise ValueError("No selected layers available.")

    H = hidden_states.float()
    U = directions.float()
    prompt_index = torch.arange(H.shape[1]) if prompt_ids is None else torch.tensor(prompt_ids, dtype=torch.long)
    H = H[:, prompt_index, :, :]

    per_layer = []
    for layer in selected_layers:
        direction = U[layer]
        proj = torch.einsum("npd,d->np", H[:, :, layer, :], direction)
        if prompt_pool == "average":
            per_layer.append(proj.mean(dim=1, keepdim=True))
        elif prompt_pool == "first":
            per_layer.append(proj[:, :1])
        else:
            per_layer.append(proj)
    return torch.cat(per_layer, dim=1).float()

