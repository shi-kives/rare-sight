"""Diagonal Fisher estimation for episodic prototypical objectives."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F


def _episodic_helpers():
    try:
        from raresight.models.episodic_sampler import sample_episode
        from raresight.models.proto_net import prototypical_forward
    except ImportError:
        from src.models.episodic_sampler import sample_episode
        from src.models.proto_net import prototypical_forward
    return sample_episode, prototypical_forward


def compute_episodic_fisher(
    model, dataset, class_to_indices, available_classes, device,
    n_episodes=100, n_way=4, n_support=5, n_query=5, seed=42,
):
    if n_episodes < 1 or n_way < 2 or n_support < 1 or n_query < 1:
        raise ValueError("Require positive episode/support/query counts and n_way >= 2")
    classes = list(available_classes)
    if len(classes) < n_way:
        raise ValueError(f"Need at least {n_way} classes, got {len(classes)}")
    for class_id in classes:
        if class_id not in class_to_indices or len(class_to_indices[class_id]) < n_support + n_query:
            raise ValueError(f"Class {class_id!r} needs at least {n_support + n_query} examples")

    sample_episode, prototypical_forward = _episodic_helpers()
    fisher = {
        name: torch.zeros_like(param, device="cpu")
        for name, param in model.named_parameters() if param.requires_grad
    }
    if not fisher:
        raise ValueError("The model has no trainable parameters to track")
    was_training = model.training
    rng = __import__("numpy").random.default_rng(seed)
    model.eval()
    valid_episodes = 0
    query_count = 0
    try:
        for _ in range(n_episodes):
            support, query, labels = sample_episode(
                dataset, class_to_indices, classes, n_way, n_support, n_query, device, rng=rng
            )
            model.zero_grad(set_to_none=True)
            _, _, _, distances, _ = prototypical_forward(model, support, query, labels, n_way, n_support)
            query_losses = F.cross_entropy(-distances, labels, reduction="none")
            if not torch.isfinite(query_losses).all():
                raise ValueError("Non-finite episodic loss while estimating Fisher")
            trainable = [(name, param) for name, param in model.named_parameters() if name in fisher]
            for query_index, query_loss in enumerate(query_losses):
                gradients = torch.autograd.grad(
                    query_loss, [param for _, param in trainable],
                    retain_graph=query_index < len(query_losses) - 1,
                    allow_unused=True,
                )
                for (name, _), gradient in zip(trainable, gradients):
                    if gradient is not None:
                        fisher[name].add_(gradient.detach().float().cpu().square())
                query_count += 1
            valid_episodes += 1
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    for value in fisher.values():
        value.div_(query_count)
    if not all(torch.isfinite(value).all() for value in fisher.values()):
        raise ValueError("Fisher estimate contains non-finite values")
    return fisher


def save_episodic_fisher_state(model, fisher, save_dir="results/continual"):
    directory = Path(save_dir)
    directory.mkdir(parents=True, exist_ok=True)
    fisher_path = directory / "fisher_diagonal.pt"
    anchor_path = directory / "anchor_weights.pt"
    torch.save({name: value.detach().cpu() for name, value in fisher.items()}, fisher_path)
    anchors = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters() if name in fisher
    }
    torch.save(anchors, anchor_path)
    return str(fisher_path), str(anchor_path)


def normalize_fisher_diagonal(fisher, target_mean=1.0):
    """Rescale a raw Fisher diagonal for numerically stable EWC coefficients.

    The raw estimate should be persisted unchanged. This helper returns a new
    mapping and its scale factor so an experiment can record both values.
    Multiplying Fisher by a constant is equivalent to dividing ``lambda_ewc``
    by that constant; it changes numerical scale, not the relative parameter
    importance ranking.
    """
    if not fisher:
        raise ValueError("fisher cannot be empty")
    if target_mean <= 0 or not torch.isfinite(torch.tensor(float(target_mean))):
        raise ValueError("target_mean must be finite and positive")
    values = [value.detach().float() for value in fisher.values()]
    if any(not torch.isfinite(value).all() or (value < 0).any() for value in values):
        raise ValueError("Fisher values must be finite and non-negative")
    mean_value = torch.cat([value.reshape(-1) for value in values]).mean()
    if mean_value <= 0:
        raise ValueError("Fisher diagonal has zero mean and cannot be normalized")
    scale = float(target_mean / mean_value.item())
    return {name: value.detach().float() * scale for name, value in fisher.items()}, scale
