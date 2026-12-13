import json
import torch
import torch.nn as nn
import mlflow
from tqdm import tqdm
import os
import random
import glob
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from src.data.datasets import PathMNISTDataset, build_class_index
from src.data.preprocessing import get_transform
from src.models.episodic_sampler import EpisodeLoader
from src.models.embedding_generator import EmbeddingGenerator
from src.models.proto_net import prototypical_loss
from src.evaluation.evaluate import evaluate

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("/training-eval")

CONFIG = {
    'backbone': 'efficientnet_b3',
    'embed_dim': 128,
    'n_way': 5,
    'k_shot': 5,
    'q_query': 15,
    'episodes_per_epoch': 100,
    'val_episodes': 50,
    'n_epochs': 30,
    'lr_head': 1e-3,
    'lr_backbone': 1e-5,
    'unfreeze_epoch': 5, # unfreeze backbone after this number of epochs
    'grad_clip': 1.0,
}

SPLIT_CONFIG_DIR = 'configs/splits'
FALLBACK_SPLIT_CONFIG = 'data/split.json'
TRAINING_SEEDS = [42, 123, 2026]

VALIDATION_EPISODE_SEED = 31415
TEST_EPISODE_SEED = 27182
TEST_EPISODES = 600
TEST_SHOTS = [1, 3, 5]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_split_config(split_config):
    if isinstance(split_config, str):
        with open(split_config, 'r', encoding = 'utf-8') as file:
            data = json.load(file)
    else:
        data = dict(split_config)

    required_keys = ['base_classes', 'novel_classes']
    for key in required_keys:
        if key not in data:
            raise ValueError(f"split configuration is missing '{key}'.")

    data['base_classes'] = [int(c) for c in data['base_classes']]
    data['novel_classes'] = [int(c) for c in data['novel_classes']]
    data.setdefault('split_id', os.path.splitext(os.path.basename(split_config))[0] if isinstance(split_config, str) else 'custom_split')
    data.setdefault('split_name', data['split_id'])

    if len(data['base_classes']) < CONFIG['n_way']:
        raise ValueError(f"split {data['split_id']} has fewer base classes than n_way.")
    if len(data['novel_classes']) != 3:
        raise ValueError(f"split {data['split_id']} must contain exactly 3 novel classes for 3-way evaluation.")
    if set(data['base_classes']) & set(data['novel_classes']):
        raise ValueError(f"split {data['split_id']} has overlapping base and novel classes.")

    return data


def train(split_config, seed):
    split = load_split_config(split_config)
    set_seed(seed)

    run_config = {
        **CONFIG,
        'base_classes': split['base_classes'],
        'novel_classes': split['novel_classes'],
        'split_id': split['split_id'],
        'split_name': split['split_name'],
        'training_seed': seed,
        'validation_episode_seed': VALIDATION_EPISODE_SEED,
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("training on device: ", device)
    print(f"split: {split['split_id']} | base: {split['base_classes']} | novel: {split['novel_classes']} | seed: {seed}")

    train_dataset = PathMNISTDataset('train', transform = get_transform('path', 'train'))
    val_dataset = PathMNISTDataset('val', transform = get_transform('path', 'test'))

    train_class_idx = build_class_index(train_dataset)
    val_class_idx = build_class_index(val_dataset)

    train_loader = EpisodeLoader(train_dataset, train_class_idx, run_config['base_classes'], run_config['n_way'], run_config['k_shot'], run_config['q_query'], run_config['episodes_per_epoch'], device)

    model = EmbeddingGenerator(run_config['backbone'], run_config['embed_dim']).to(device)
    model.freeze_backbone()

    optimizer = torch.optim.Adam(model.projection.parameters(), lr=run_config['lr_head'])

    model_dir = os.path.join('results', 'models', split['split_id'])
    model_path = os.path.join(model_dir, f"seed_{seed}.pt")
    os.makedirs(model_dir, exist_ok=True)

    with mlflow.start_run(run_name = f"{split['split_id']}_{run_config['backbone']}_seed_{seed}"):
        mlflow.log_params({
            key: json.dumps(value) if isinstance(value, (list, dict)) else value
            for key, value in run_config.items()
        })
        mlflow.set_tags({
            'split_id': split['split_id'],
            'split_name': split['split_name'],
            'training_seed': str(seed),
            'base_classes': ','.join(map(str, split['base_classes'])),
            'novel_classes': ','.join(map(str, split['novel_classes'])),
            'run_type': 'training',
        })

        best_val_accuracy = -1.0

        for epoch in range(run_config['n_epochs']):
            if epoch == run_config['unfreeze_epoch']:
                model.unfreeze_last_block()
                optimizer.add_param_group({
                    'params': [p for p in model.backbone.parameters() if p.requires_grad],
                    'lr': run_config['lr_backbone']
                })
                print(f"epoch {epoch}: unfroze last block of backbone {run_config['backbone']}")

            model.train()

            epoch_losses, epoch_accuracies = [], []

            for support, query, labels in tqdm(train_loader, desc = f"epoch {epoch + 1}"):
                optimizer.zero_grad()

                loss, accuracy, _ = prototypical_loss(model, support, query, labels, run_config['n_way'], run_config['k_shot'])

                loss.backward()

                nn.utils.clip_grad_norm_(model.parameters(), run_config['grad_clip'])

                optimizer.step()

                epoch_losses.append(loss.item())
                epoch_accuracies.append(float(accuracy))

            if not epoch_losses:
                raise RuntimeError("EpisodeLoader produced no training episodes.")

            train_loss = sum(epoch_losses) / len(epoch_losses)
            train_accuracy = sum(epoch_accuracies) / len(epoch_accuracies)

            val_accuracy, val_conf_int, val_metrics = evaluate(
                model, val_dataset, val_class_idx, run_config['base_classes'],
                run_config['n_way'], run_config['k_shot'], run_config['q_query'],
                run_config['val_episodes'], device, seed=VALIDATION_EPISODE_SEED
            )

            print(f"-- epoch {epoch + 1}/{run_config['n_epochs']} --")
            print(f"training loss: {train_loss:.4f}, training accuracy: {train_accuracy:.4f}, validation accuracy: {val_accuracy:.4f} +- {val_conf_int:.4f}")
            print("classification metrics: ")
            print(f"F1-Score: {val_metrics['macro_f1']:.4f}")
            print(f"Balanced Accuracy: {val_metrics['balanced_accuracy']:.4f}")
            print(f"Per-Class Recall: {val_metrics['per_class_recall']}")
            print(f"Per-Class Precision: {val_metrics['per_class_precision']}")
            print("Confusion Matrix: ")
            print(val_metrics['confusion_matrix'])

            cm_png = ConfusionMatrixDisplay(confusion_matrix=val_metrics['confusion_matrix'], display_labels=val_metrics['class_labels'])
            fig, ax = plt.subplots(figsize=(5, 5))
            cm_png.plot(ax=ax)

            mlflow.log_metric('train_loss', train_loss, step = epoch)
            mlflow.log_metric('train_accuracy', train_accuracy, step = epoch)
            mlflow.log_metric('val_accuracy', val_accuracy, step = epoch)
            mlflow.log_metric('val_ci_half_width', val_conf_int, step = epoch)
            mlflow.log_metric('val_f1_macro', val_metrics['macro_f1'], step = epoch)
            mlflow.log_metric('val_balanced_accuracy', val_metrics['balanced_accuracy'], step = epoch)
            mlflow.log_metrics({
                f"val_recall_class_{class_id}": float(value)
                for class_id, value in val_metrics['per_class_recall'].items()
            }, step=epoch)
            mlflow.log_metrics({
                f"val_precision_class_{class_id}": float(value)
                for class_id, value in val_metrics['per_class_precision'].items()
            }, step=epoch)

            mlflow.log_figure(fig, f"val_conf_mat_epoch_{epoch + 1}.png")
            plt.close(fig)

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy

                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "config": run_config,
                    "split_id": split['split_id'],
                    "split_name": split['split_name'],
                    "base_classes": split['base_classes'],
                    "novel_classes": split['novel_classes'],
                    "epoch": epoch,
                    "best_val_accuracy": best_val_accuracy,
                    "training_seed": seed,
                    "validation_episode_seed": VALIDATION_EPISODE_SEED,
                }

                torch.save(checkpoint, model_path)
                mlflow.log_artifact(model_path, artifact_path='checkpoints')
                print(f"saved best model to {model_path} with val accuracy: {val_accuracy:.4f}")

    return model_path


def evaluate_test(split_config, seed, model_path=None):
    split = load_split_config(split_config)
    print("test evaluation started")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("testing on device: ", device)

    if model_path is None:
        model_path = os.path.join('results', 'models', split['split_id'], f"seed_{seed}.pt")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    if checkpoint.get('split_id') != split['split_id']:
        raise ValueError(f"checkpoint split '{checkpoint.get('split_id')}' does not match requested split '{split['split_id']}'.")
    if checkpoint.get('training_seed') != seed:
        raise ValueError(f"checkpoint seed '{checkpoint.get('training_seed')}' does not match requested seed '{seed}'.")
    if checkpoint.get('novel_classes') != split['novel_classes']:
        raise ValueError("checkpoint novel classes do not match the requested split configuration.")

    model = EmbeddingGenerator(CONFIG['backbone'], CONFIG['embed_dim'], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_dataset = PathMNISTDataset(split = 'test', transform = get_transform('path', 'test'))
    test_class_idx = build_class_index(dataset = test_dataset)

    with mlflow.start_run(run_name = f"{split['split_id']}_{CONFIG['backbone']}_seed_{seed}_test"):
        mlflow.log_params({
            'split_id': split['split_id'],
            'split_name': split['split_name'],
            'training_seed': seed,
            'evaluation_episode_seed': TEST_EPISODE_SEED,
            'novel_classes': json.dumps(split['novel_classes']),
            'base_classes': json.dumps(split['base_classes']),
            'checkpoint_path': model_path,
            'checkpoint_epoch': checkpoint['epoch'],
            'best_val_accuracy': checkpoint['best_val_accuracy'],
            'n_test_episodes': TEST_EPISODES,
            'n_way': 3,
            'q_query': 15,
        })
        mlflow.set_tags({
            'split_id': split['split_id'],
            'split_name': split['split_name'],
            'training_seed': str(seed),
            'evaluation_episode_seed': str(TEST_EPISODE_SEED),
            'run_type': 'test_evaluation',
        })

        results = {}

        for k_shot in TEST_SHOTS:
            test_acc, test_ci, test_metrics = evaluate(
                model = model,
                dataset = test_dataset,
                class_index = test_class_idx,
                available_classes = split['novel_classes'],
                n_way = 3,
                k_shot = k_shot,
                q_query = 15,
                n_episodes = TEST_EPISODES,
                device = device,
                seed = TEST_EPISODE_SEED
            )

            results[k_shot] = (test_acc, test_ci, test_metrics)

            print(f"\n---- 3-way {k_shot}-shot results ----")
            print(f"Accuracy: {test_acc:.4f} +- {test_ci:.4f}")
            print(f"Macro F1: {test_metrics['macro_f1']:.4f}")
            print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
            print(f"Per-Class Recall: {test_metrics['per_class_recall']}")
            print(f"Per-Class Precision: {test_metrics['per_class_precision']}")
            print(f"Confusion Matrix:\n{test_metrics['confusion_matrix']}")

            prefix = f"test_3way_{k_shot}shot"
            mlflow.log_metrics({
                f"{prefix}_accuracy": float(test_acc),
                f"{prefix}_ci_half_width": float(test_ci),
                f"{prefix}_macro_f1": float(test_metrics['macro_f1']),
                f"{prefix}_balanced_accuracy": float(test_metrics['balanced_accuracy']),
            })
            mlflow.log_metrics({
                f"{prefix}_recall_class_{class_id}": float(value)
                for class_id, value in test_metrics['per_class_recall'].items()
            })
            mlflow.log_metrics({
                f"{prefix}_precision_class_{class_id}": float(value)
                for class_id, value in test_metrics['per_class_precision'].items()
            })

            cm_png = ConfusionMatrixDisplay(
                confusion_matrix=test_metrics['confusion_matrix'],
                display_labels=test_metrics['class_labels']
            )
            fig, ax = plt.subplots(figsize=(5, 5))
            cm_png.plot(ax=ax)
            mlflow.log_figure(fig, f"{prefix}_confusion_matrix.png")
            plt.close(fig)

    return results


def run_experiments():
    split_paths = sorted(glob.glob(os.path.join(SPLIT_CONFIG_DIR, '*.json')))
    if not split_paths:
        split_paths = [FALLBACK_SPLIT_CONFIG]

    for split_path in split_paths:
        split = load_split_config(split_path)

        for seed in TRAINING_SEEDS:
            checkpoint_path = train(split, seed)
            evaluate_test(split, seed, checkpoint_path)


if __name__ == '__main__':
    run_experiments()
