import numpy as np
import scipy.stats as stats
import torch
import re
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
from tqdm import tqdm
from ..models.episodic_sampler import sample_episode
from ..models.proto_net import prototypical_forward, compute_prototypes
from data.mapping import CLASS_MAPPING_NAMES

def evaluate(model, dataset, class_index, available_classes, n_way, k_shot, q_query, n_episodes, device, seed=42):
    original_modes = {module: module.training for module in model.modules()}

    if len(available_classes) < n_way:
        raise Exception(f"number of classes available ({available_classes}) is less than n_way ({n_way})!")
    if not available_classes:
        raise ValueError("available_classes cannot be empty.")

    rng = np.random.default_rng(seed)

    try:
        model.eval()

        episode_accuracies = []
        all_true_labels = []
        all_pred_labels = []

        class_labels = sorted(available_classes)

        with torch.no_grad():
            for _ in tqdm(range(n_episodes), desc=f"{n_way}-way {k_shot}-shot"):
                support, query, labels, episode_classes = sample_episode(dataset, class_index, available_classes, n_way, k_shot, q_query, device, return_classes=True, rng=rng)
                _, accuracy, _, distances, local_predictions = prototypical_forward(model, support, query, labels, n_way, k_shot)

                # Map local labels back to original PathMNIST class IDs.
                local_true = labels.cpu().numpy()
                local_pred = local_predictions.cpu().numpy()

                global_true = np.asarray(episode_classes)[local_true]
                global_pred = np.asarray(episode_classes)[local_pred]

                episode_accuracies.append(accuracy)
                all_true_labels.extend(global_true.tolist())
                all_pred_labels.extend(global_pred.tolist())


    finally:
        for module, mode in original_modes.items():
            module.training = mode

    mean_accuracy = np.mean(episode_accuracies)

    sem = stats.sem(episode_accuracies)
    ci_low, ci_high = stats.t.interval(confidence=0.95, df=len(episode_accuracies) - 1, loc=mean_accuracy, scale=sem)

    ci_half_width = float((ci_high - ci_low) / 2)

    macro_f1 = f1_score(all_true_labels, all_pred_labels, labels=class_labels, average="macro", zero_division=0)

    recalls = recall_score(all_true_labels, all_pred_labels, labels=class_labels, average=None,zero_division=0)

    precisions = precision_score(all_true_labels, all_pred_labels, labels=class_labels, average=None,zero_division=0)


    matrix = confusion_matrix(all_true_labels, all_pred_labels, labels=class_labels)

    metrics = {
        "macro_f1": float(macro_f1),
        "per_class_recall": {int(class_id): float(recall) for class_id, recall in zip(class_labels, recalls)},
        "per_class_precision": {int(class_id): float(precision) for class_id, precision in zip(class_labels, precisions)},
        "confusion_matrix": matrix,
        "class_labels": [int(c) for c in class_labels]
    }

    return mean_accuracy, ci_half_width, metrics


def _class_id(value):
    """Normalize PathMNIST ids, ``class_3`` strings, or display names to ids."""
    if torch.is_tensor(value):
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, np.integer)):
        return int(value)
    text = str(value).strip()
    match = re.fullmatch(r"class[_\s-]*(\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    if text in CLASS_MAPPING_NAMES:
        return int(CLASS_MAPPING_NAMES[text])
    raise ValueError(f"Cannot map retrieval class label {value!r} to a PathMNIST class id")


def k_retrieval_metrics(model, test_images, test_labels, support_collection, k, device):
    """Compute macro Precision@K and Recall@K for same-class retrieval.

    ``test_labels`` are consumed only after each image embedding is generated;
    labels are never passed to the embedding model or Chroma query. Recall uses
    the number of relevant support records for that query's class as denominator.
    """
    if isinstance(k, bool) or int(k) < 1:
        raise ValueError("k must be a positive integer")
    if len(test_images) != len(test_labels):
        raise ValueError("test_images and test_labels must have equal lengths")
    if len(test_images) == 0:
        raise ValueError("At least one test image is required")
    support_count = int(support_collection.count())
    if support_count < 1:
        raise ValueError("support_collection is empty")

    support_metadata = support_collection.get(include=["metadatas"]).get("metadatas") or []
    relevant_counts = {}
    for metadata in support_metadata:
        class_id = _class_id(metadata.get("class", metadata.get("class_id")))
        relevant_counts[class_id] = relevant_counts.get(class_id, 0) + 1

    original_modes = {module: module.training for module in model.modules()}
    precisions, recalls = [], []
    try:
        model.eval()
        with torch.inference_mode():
            for image_tensor, true_label in zip(test_images, test_labels):
                if image_tensor.ndim == 3:
                    image_tensor = image_tensor.unsqueeze(0)
                if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
                    raise ValueError("Each test image must have shape (C,H,W) or (1,C,H,W)")
                embedding = model(image_tensor.to(device))
                if embedding.ndim != 2 or embedding.shape[0] != 1:
                    raise ValueError("model must return a single (1,D) embedding")
                query = embedding[0].detach().cpu().float().numpy().tolist()
                n_results = min(int(k), support_count)
                result = support_collection.query(
                    query_embeddings=[query], n_results=n_results, include=["metadatas"]
                )
                metadata = (result.get("metadatas") or [[]])[0]
                if not metadata:
                    continue
                true_id = _class_id(true_label)
                relevant_retrieved = sum(
                    _class_id(item.get("class", item.get("class_id"))) == true_id
                    for item in metadata
                )
                precisions.append(relevant_retrieved / len(metadata))
                denominator = relevant_counts.get(true_id, 0)
                recalls.append(relevant_retrieved / denominator if denominator else 0.0)
    finally:
        for module, training_mode in original_modes.items():
            module.training = training_mode

    if not precisions:
        raise ValueError("No retrieval results were returned for the test images")
    return {
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "n_queries": len(precisions),
        "k": int(k),
    }


def k_retrieval_precision(model, test_images, test_labels, support_collection, k, device):
    """Backward-compatible Precision@K interface."""
    return k_retrieval_metrics(model, test_images, test_labels, support_collection, k, device)["precision_at_k"]


def k_retrieval_recall(model, test_images, test_labels, support_collection, k, device):
    """Macro Recall@K; relevant support records are defined by class match."""
    return k_retrieval_metrics(model, test_images, test_labels, support_collection, k, device)["recall_at_k"]

def distance_threshold(model, dataset, class_index, available_classes, n_way, k_shot, q_query, proto_collection, n_episodes = 200, percentile = 95, device = None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    was_training = model.training
    model.eval()
    min_distances = []

    with torch.no_grad():
        for _ in range(n_episodes):
            support, query, labels = sample_episode(dataset, class_index, available_classes, n_way = n_way, k_shot = k_shot, q_query = q_query, device = device)
            C, H, W = support.shape[2:]

            support_embeddings = model(support.view(n_way * k_shot, C, H, W))
            prototypes = compute_prototypes(support_embeddings, n_way, k_shot)
            query_embeddings = model(query)

            dists = torch.cdist(query_embeddings, prototypes, p = 2)
            min_d = dists.min(dim = 1).values

            predictions = dists.argmin(dim = 1)
            correct = predictions == labels
            min_distances.extend(min_d[correct].cpu().numpy().tolist())

    if len(min_distances) == 0:
        raise ValueError("No correctly classified query distances available for threshold estimation.")

    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    threshold = float(np.percentile(min_distances, percentile))       
    print(f"distance threshold ({percentile}%): {threshold:.4f}")
    model.train(was_training)
    return threshold
