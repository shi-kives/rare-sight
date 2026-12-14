"""EWC regularization and replay-assisted incremental fine-tuning."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ewc_penalty(model, anchor_weights, fisher, lambda_ewc):
    if lambda_ewc < 0:
        raise ValueError("lambda_ewc must be non-negative")
    params = list(model.named_parameters())
    if not params:
        raise ValueError("model has no parameters")
    penalty = params[0][1].new_zeros(())
    for name, param in params:
        if not param.requires_grad or name not in fisher or name not in anchor_weights:
            continue
        anchor = anchor_weights[name].to(device=param.device, dtype=param.dtype)
        importance = fisher[name].to(device=param.device, dtype=param.dtype)
        if anchor.shape != param.shape or importance.shape != param.shape:
            raise ValueError(f"EWC tensor shape mismatch for parameter {name!r}")
        penalty = penalty + (importance * (param - anchor).square()).sum()
    return (float(lambda_ewc) / 2.0) * penalty


def needs_finetuning(new_prototype, existing_prototypes, class_names, threshold=2.0):
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    new = torch.as_tensor(new_prototype).float().reshape(-1)
    existing = torch.as_tensor(existing_prototypes, device=new.device).float()
    if existing.numel() == 0:
        return False, None
    if existing.ndim != 2 or existing.shape[1] != new.numel():
        raise ValueError("existing_prototypes must have shape (classes, embedding_dim)")
    if len(class_names) != existing.shape[0]:
        raise ValueError("class_names length must match existing_prototypes")
    if not torch.isfinite(new).all() or not torch.isfinite(existing).all():
        raise ValueError("prototype values must be finite")
    distances = torch.linalg.vector_norm(existing - new.unsqueeze(0), dim=1)
    index = int(distances.argmin().item())
    closest = class_names[index]
    if float(distances[index]) < threshold:
        return True, closest
    return False, None


def _class_centroid_loss(embeddings, labels):
    unique = torch.unique(labels, sorted=True)
    if unique.numel() < 2:
        raise ValueError("Incremental metric training needs the incoming class and at least one replay class")
    prototypes = torch.stack([embeddings[labels == label].mean(dim=0) for label in unique])
    local_labels = torch.searchsorted(unique, labels)
    distances = torch.cdist(embeddings, prototypes, p=2)
    return F.cross_entropy(-distances, local_labels)


def incremental_finetune(
    model, new_class_images, class_name, anchor_weights, fisher, replay_buffer,
    lambda_ewc=5000.0, n_epochs=30, lr=1e-4, device=None,
    replay_per_class=2, replay_weight=0.5,
):
    if n_epochs < 1 or lr <= 0 or replay_weight < 0:
        raise ValueError("n_epochs and lr must be positive; replay_weight must be non-negative")
    if new_class_images.ndim < 2 or new_class_images.shape[0] < 2:
        raise ValueError("new_class_images must contain at least two batched images")
    if len(replay_buffer) == 0:
        raise ValueError("Replay buffer is empty; add old-class exemplars before fine-tuning")
    if device is None:
        device = next(model.parameters()).device
    new_class_images = new_class_images.to(device)
    replay_images, replay_labels = replay_buffer.sample_batch(n_per_class=replay_per_class)
    if replay_images is None or not replay_labels:
        raise ValueError("Replay buffer did not yield any old-class examples")
    replay_images = replay_images.to(device)
    new_label = replay_buffer.class_to_label.get(class_name)
    if new_label is None:
        new_label = max(replay_buffer.class_to_label.values(), default=-1) + 1
    labels = torch.tensor(replay_labels + [int(new_label)] * len(new_class_images), device=device)
    images = torch.cat([replay_images, new_class_images], dim=0)

    modes = {module: module.training for module in model.modules()}
    requires_grad = {param: param.requires_grad for param in model.parameters()}
    if hasattr(model, "freeze_backbone"):
        model.freeze_backbone()
    if hasattr(model, "unfreeze_last_block"):
        model.unfreeze_last_block()
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters after unfreezing the model")
    optimizer = torch.optim.Adam(trainable, lr=lr)
    history = []
    try:
        model.train()
        for _ in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            embeddings = model(images)
            if embeddings.ndim != 2 or embeddings.shape[0] != images.shape[0]:
                raise ValueError("model must return an (N, D) embedding matrix")
            unique = torch.unique(labels, sorted=True)
            if unique.numel() < 2:
                raise ValueError("Replay batch must include at least one old class and the incoming class")
            prototypes = torch.stack([embeddings[labels == label].mean(dim=0) for label in unique])
            local_labels = torch.searchsorted(unique, labels)
            distances = torch.cdist(embeddings, prototypes, p=2)
            n_replay = len(replay_images)
            replay_loss = F.cross_entropy(distances[:n_replay].neg(), local_labels[:n_replay])
            task_loss = F.cross_entropy(distances[n_replay:].neg(), local_labels[n_replay:])
            penalty = ewc_penalty(model, anchor_weights, fisher, lambda_ewc)
            total = task_loss + penalty + float(replay_weight) * replay_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            history.append({
                "total": float(total.detach()),
                "task": float(task_loss.detach()),
                "ewc": float(penalty.detach()),
                "replay": float(replay_loss.detach()),
            })
    finally:
        for param, value in requires_grad.items():
            param.requires_grad = value
        for module, mode in modes.items():
            module.training = mode
    return history


def evaluate_backward_transfer(model, evaluate_fn, *args, **kwargs):
    """Run a caller-supplied episodic evaluator without changing its model mode."""
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            value = evaluate_fn(model, *args, **kwargs)
        if not torch.isfinite(torch.as_tensor(value)).all():
            raise ValueError("backward-transfer evaluator returned a non-finite score")
        return float(value)
    finally:
        model.train(was_training)
