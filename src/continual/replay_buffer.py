"""Small, class-balanced image replay memory used during incremental updates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class ReplayBuffer:
    """Keep at most ``k_per_class`` representative CPU images per class.

    Representatives are selected by greedy herding in the model's embedding
    space. Labels are stable across updates and persisted with the images.
    """

    def __init__(self, k_per_class: int = 5) -> None:
        if isinstance(k_per_class, bool) or k_per_class < 1:
            raise ValueError("k_per_class must be a positive integer")
        self.k_per_class = int(k_per_class)
        self.buffer: dict[str, dict[str, Any]] = {}
        self.class_to_label: dict[str, int] = {}

    def add_class(self, class_name, images_tensor, model, device=None, label=None):
        name = str(class_name).strip()
        if not name:
            raise ValueError("class_name cannot be empty")
        if not torch.is_tensor(images_tensor) or images_tensor.ndim < 2 or images_tensor.shape[0] == 0:
            raise ValueError("images_tensor must contain at least one batched image")
        if device is None:
            device = next(model.parameters()).device
        if label is None:
            label = self.class_to_label.get(name)
        if label is None:
            label = max(self.class_to_label.values(), default=-1) + 1
        label = int(label)

        modes = {module: module.training for module in model.modules()}
        try:
            model.eval()
            with torch.inference_mode():
                embeddings = model(images_tensor.to(device))
        finally:
            for module, mode in modes.items():
                module.training = mode
        if embeddings.ndim != 2 or embeddings.shape[0] != images_tensor.shape[0]:
            raise ValueError(f"model must return (N, D) embeddings; got {tuple(embeddings.shape)}")
        if not torch.isfinite(embeddings).all():
            raise ValueError("model produced non-finite embeddings")

        embeddings = embeddings.detach().float().cpu()
        target = embeddings.mean(dim=0)
        chosen: list[int] = []
        remaining = set(range(len(embeddings)))
        running_sum = torch.zeros_like(target)
        for step in range(min(self.k_per_class, len(embeddings))):
            # Deterministic tie-breaking comes from iterating sorted indices.
            best_idx = min(
                remaining,
                key=lambda i: (torch.linalg.vector_norm((running_sum + embeddings[i]) / (step + 1) - target).item(), i),
            )
            chosen.append(best_idx)
            remaining.remove(best_idx)
            running_sum += embeddings[best_idx]

        self.class_to_label[name] = label
        self.buffer[name] = {
            "images": images_tensor.detach().cpu()[chosen].contiguous(),
            "label": label,
        }
        return chosen

    def update_class(self, class_name, new_images_tensor, model, device=None):
        name = str(class_name).strip()
        if name in self.buffer:
            combined = torch.cat([self.buffer[name]["images"], new_images_tensor.detach().cpu()], dim=0)
            label = self.buffer[name]["label"]
        else:
            combined, label = new_images_tensor, None
        return self.add_class(name, combined, model, device=device, label=label)

    def sample_batch(self, n_per_class: int = 2, generator=None):
        if isinstance(n_per_class, bool) or n_per_class < 1:
            raise ValueError("n_per_class must be a positive integer")
        images, labels = [], []
        for name in sorted(self.buffer):
            item = self.buffer[name]
            class_images = item["images"]
            if class_images.shape[0] == 0:
                continue
            take = min(n_per_class, class_images.shape[0])
            indices = torch.randperm(class_images.shape[0], generator=generator)[:take]
            images.append(class_images[indices])
            labels.extend([int(item["label"])] * take)
        if not images:
            return None, None
        return torch.cat(images, dim=0), labels

    def get_all_classes(self):
        return list(self.buffer)

    def __len__(self):
        return len(self.buffer)

    def __contains__(self, class_name):
        return class_name in self.buffer

    def save(self, path):
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": 1,
            "buffer": self.buffer,
            "class_to_label": self.class_to_label,
            "k_per_class": self.k_per_class,
        }, target)
        return str(target)

    @classmethod
    def load(cls, path):
        target = Path(path)
        if not target.exists():
            return cls()
        try:
            data = torch.load(target, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch versions predating weights_only
            data = torch.load(target, map_location="cpu")
        required = {"buffer", "class_to_label", "k_per_class"}
        if not isinstance(data, dict) or not required.issubset(data):
            raise ValueError(f"Invalid replay buffer file: {target}")
        result = cls(k_per_class=data["k_per_class"])
        result.buffer = data["buffer"]
        result.class_to_label = {str(k): int(v) for k, v in data["class_to_label"].items()}
        for name, item in result.buffer.items():
            if "images" not in item or "label" not in item or not torch.is_tensor(item["images"]):
                raise ValueError(f"Invalid replay entry for class {name!r}")
        return result
