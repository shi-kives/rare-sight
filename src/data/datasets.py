import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "raw"
CACHE_ROOT = PROJECT_ROOT / "data" / "cache"


def _extract_split_arrays(split):
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown PathMNIST split: {split}")
    archive_path = DATA_ROOT / "pathmnist_224.npz"
    if not archive_path.is_file():
        raise FileNotFoundError(f"PathMNIST NPZ file not found: {archive_path}")

    stat = archive_path.stat()
    cache_dir = CACHE_ROOT / f"pathmnist_224_{stat.st_size}_{stat.st_mtime_ns}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    member_names = (f"{split}_images.npy", f"{split}_labels.npy")
    output_paths = tuple(cache_dir / name for name in member_names)

    with zipfile.ZipFile(archive_path) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        missing = [name for name in member_names if name not in infos]
        if missing:
            raise ValueError(f"NPZ is missing expected arrays: {missing}")
        required_bytes = sum(
            infos[name].file_size for name, path in zip(member_names, output_paths)
            if not path.is_file() or path.stat().st_size != infos[name].file_size
        )
        free_bytes = shutil.disk_usage(cache_dir).free
        safety_margin = 512 * 1024**2
        if required_bytes and free_bytes < required_bytes + safety_margin:
            raise OSError(
                f"Not enough local disk space to extract {split}: need about "
                f"{required_bytes / 1024**3:.2f} GB plus a safety margin, have "
                f"{free_bytes / 1024**3:.2f} GB free at {cache_dir}."
            )
        if required_bytes:
            print(f"Preparing the {split} PathMNIST memory-map cache ({required_bytes / 1024**3:.2f} GB) at {cache_dir}.")
        for member_name, output_path in zip(member_names, output_paths):
            expected_size = infos[member_name].file_size
            if output_path.is_file() and output_path.stat().st_size == expected_size:
                continue
            temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
            try:
                with archive.open(member_name) as source, temporary_path.open("wb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024**2)
                if temporary_path.stat().st_size != expected_size:
                    raise IOError(f"Extracted size mismatch for {member_name}.")
                os.replace(temporary_path, output_path)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()

    images = np.load(output_paths[0], mmap_mode="r", allow_pickle=False)
    labels = np.load(output_paths[1], mmap_mode="r", allow_pickle=False)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(f"{split}: image and label counts do not match.")
    return images, labels


class _PathMNISTMemmap:
    def __init__(self, split):
        self.imgs, self.labels = _extract_split_arrays(split)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        image = Image.fromarray(self.imgs[index])
        label = self.labels[index].astype(int)
        return image, label


class PathMNISTDataset(Dataset):
    def __init__(self, split, transform=None):
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        self.base = _PathMNISTMemmap(split)
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        image, label = self.base[idx]
        np_image = np.asarray(image)
        if self.transform:
            np_image = self.transform(image=np_image)["image"]
        else:
            raise ValueError("A transform is required when retrieving a PathMNIST item.")
        label_int = int(label[0]) if hasattr(label, "__len__") else int(label)
        return np_image, label_int


def build_class_index(dataset):
    class_index = {}
    labels = np.asarray(dataset.base.labels).reshape(-1)
    for idx, label in enumerate(labels):
        class_index.setdefault(int(label), []).append(idx)
    return class_index
