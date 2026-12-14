import torch
from torch import nn

from src.evaluation.evaluate import k_retrieval_metrics, k_retrieval_precision, k_retrieval_recall


class IdentityEmbedder(nn.Module):
    def forward(self, images):
        return images.flatten(1)


class TinyCollection:
    def __init__(self):
        self.metadatas = [
            {"class": "class_0"}, {"class": "class_0"},
            {"class": "class_1"}, {"class": "class_1"},
        ]

    def count(self):
        return len(self.metadatas)

    def get(self, include=None):
        return {"metadatas": self.metadatas}

    def query(self, query_embeddings, n_results, include=None):
        class_id = 0 if query_embeddings[0][0] < 0.5 else 1
        hits = [m for m in self.metadatas if m["class"] == f"class_{class_id}"][:n_results]
        return {"metadatas": [hits]}


def test_precision_recall_at_k_and_mode_restore():
    model = IdentityEmbedder()
    model.train()
    metrics = k_retrieval_metrics(
        model,
        [torch.tensor([[[0.0]]]), torch.tensor([[[1.0]]])],
        [0, 1],
        TinyCollection(),
        k=2,
        device=torch.device("cpu"),
    )
    assert metrics == {"precision_at_k": 1.0, "recall_at_k": 1.0, "n_queries": 2, "k": 2}
    assert k_retrieval_precision(model, [torch.tensor([[[0.0]]])], [0], TinyCollection(), 2, "cpu") == 1.0
    assert k_retrieval_recall(model, [torch.tensor([[[1.0]]])], [1], TinyCollection(), 2, "cpu") == 1.0
    assert model.training
