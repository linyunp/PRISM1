from __future__ import annotations

import torch

EPS = 1e-8
SCORE_MODES = {"salience", "invariance", "salience_x_invariance"}


def _require_binary_labels(labels: torch.Tensor) -> None:
    labels = labels.to(torch.long)
    if not torch.any(labels == 1) or not torch.any(labels == 0):
        raise ValueError("Both positive and negative samples are required.")


def compute_prompt_layer_direction_and_ratio(H: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    H = H.float()
    labels = labels.to(torch.long)
    _require_binary_labels(labels)
    mu_pos = H[labels == 1].mean(dim=0)
    mu_neg = H[labels == 0].mean(dim=0)
    theta = mu_pos - mu_neg
    theta = theta / (theta.norm() + EPS)

    X = H - H.mean(dim=0, keepdim=True)
    denom = max(int(H.shape[0]) - 1, 1)
    total_var = (X**2).sum() / denom
    proj = X @ theta
    direction_var = (proj**2).sum() / denom
    ratio = direction_var / (total_var + EPS)
    return theta, ratio


def compute_invariant_subspace(
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    top_k: int,
    score_mode: str = "salience_x_invariance",
    skip_embedding_layer: bool = True,
) -> dict:
    if score_mode not in SCORE_MODES:
        raise ValueError(f"score_mode must be one of {sorted(SCORE_MODES)}.")
    if hidden_states.ndim != 4:
        raise ValueError("hidden_states must have shape [N, P, L, D].")

    hidden_states = hidden_states.float()
    labels = labels.to(torch.long)
    _require_binary_labels(labels)
    _, P, L, D = hidden_states.shape

    prompt_ratios = torch.zeros((P, L), dtype=torch.float32)
    prompt_dirs = torch.zeros((P, L, D), dtype=torch.float32)
    directions = torch.zeros((L, D), dtype=torch.float32)
    invariance = torch.zeros((L,), dtype=torch.float32)

    for layer in range(L):
        layer_dirs = []
        for prompt_idx in range(P):
            theta, ratio = compute_prompt_layer_direction_and_ratio(hidden_states[:, prompt_idx, layer, :], labels)
            prompt_dirs[prompt_idx, layer] = theta
            prompt_ratios[prompt_idx, layer] = ratio
            layer_dirs.append(theta)

        Theta = torch.stack(layer_dirs, dim=0).float()
        _, S, Vh = torch.linalg.svd(Theta, full_matrices=False)
        direction = Vh[0]
        directions[layer] = direction / (direction.norm() + EPS)
        invariance[layer] = (S[0] ** 2) / ((S**2).sum() + EPS)

    R_bar = prompt_ratios.mean(dim=0)
    if score_mode == "salience":
        scores = R_bar.clone()
    elif score_mode == "invariance":
        scores = invariance.clone()
    else:
        scores = R_bar * invariance

    candidate_layers = torch.arange(1 if skip_embedding_layer else 0, L)
    if top_k > len(candidate_layers):
        raise ValueError(f"top_k={top_k} exceeds candidate layer count {len(candidate_layers)}.")
    selected_scores = scores[candidate_layers]
    top_pos = torch.topk(selected_scores, k=top_k).indices
    top_layers = candidate_layers[top_pos].tolist()

    return {
        "directions": directions,
        "prompt_directions": prompt_dirs,
        "prompt_R": prompt_ratios,
        "R_bar": R_bar,
        "I": invariance,
        "scores": scores,
        "top_layers": [int(x) for x in top_layers],
        "score_mode": score_mode,
        "skip_embedding_layer": bool(skip_embedding_layer),
    }

