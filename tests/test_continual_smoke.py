"""Fast CPU checks for continual-learning primitives (no real images required)."""

import torch
from torch import nn

from src.continual.ewc import ewc_penalty, incremental_finetune, needs_finetuning
from src.continual.fisher import compute_episodic_fisher, normalize_fisher_diagonal
from src.continual.replay_buffer import ReplayBuffer


class TinyEmbedder(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(2, 3)

    def forward(self, images):
        return self.projection(images.reshape(images.shape[0], 2))


class TinyDataset:
    def __init__(self):
        self.rows = []
        for label, offset in ((0, -1.0), (1, 1.0)):
            for i in range(6):
                self.rows.append((torch.tensor([[[offset + i * 0.02]], [[offset - i * 0.01]]]), label))

    def __getitem__(self, index):
        return self.rows[index]

    def __len__(self):
        return len(self.rows)


def test_continual_cpu_smoke(tmp_path):
    torch.manual_seed(7)
    model = TinyEmbedder()
    dataset = TinyDataset()
    class_index = {0: list(range(6)), 1: list(range(6, 12))}

    fisher = compute_episodic_fisher(
        model, dataset, class_index, [0, 1], torch.device("cpu"),
        n_episodes=2, n_way=2, n_support=2, n_query=2, seed=5,
    )
    anchors = {name: param.detach().clone() for name, param in model.named_parameters()}
    assert fisher and all(torch.isfinite(value).all() for value in fisher.values())
    assert any((value > 0).any() for value in fisher.values())
    normalized_fisher, scale = normalize_fisher_diagonal(fisher)
    assert scale > 0
    assert abs(torch.cat([value.flatten() for value in normalized_fisher.values()]).mean().item() - 1.0) < 1e-5
    assert ewc_penalty(model, anchors, fisher, 10).item() == 0.0
    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    perturbed_penalty = ewc_penalty(model, anchors, normalized_fisher, 10)
    assert perturbed_penalty.item() > 0
    assert ewc_penalty(model, anchors, normalized_fisher, 100).item() > perturbed_penalty.item()
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(anchors[name])

    buffer = ReplayBuffer(k_per_class=2)
    old_images = torch.stack([dataset[i][0] for i in class_index[0]])
    new_images = torch.stack([dataset[i][0] for i in class_index[1]])
    buffer.add_class("old", old_images, model, label=0)
    sampled_images, sampled_labels = buffer.sample_batch(n_per_class=1)
    assert sampled_images.shape[0] == 1 and sampled_labels == [0]

    saved_path = tmp_path / "replay.pt"
    buffer.save(saved_path)
    restored = ReplayBuffer.load(saved_path)
    assert restored.get_all_classes() == ["old"]

    history = incremental_finetune(
        model, new_images, "new", anchors, fisher, buffer,
        lambda_ewc=1.0, n_epochs=2, lr=1e-3, device="cpu",
    )
    assert len(history) == 2
    assert all(torch.isfinite(torch.tensor(row["total"])) for row in history)
    assert needs_finetuning(torch.tensor([0.0, 0.0]), torch.tensor([[0.1, 0.0]]), ["old"], 0.5) == (True, "old")
