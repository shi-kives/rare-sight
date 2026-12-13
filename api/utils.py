import io
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

from src.data.preprocessing import get_transform
from src.models.embedding_generator import EmbeddingGenerator

logger = logging.getLogger("uvicorn")
CLASS_NAMES = {
    0: "Adipose Tissue", 1: "Background", 2: "Debris", 3: "Lymphocytes",
    4: "Mucus", 5: "Smooth Muscle", 6: "Normal Colon Mucosa",
    7: "Cancer-Associated Stroma", 8: "Colorectal Adenocarcinoma Epithelium",
}
MAX_IMAGE_BYTES = 10 * 1024 * 1024

def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    if not image_bytes:
        raise ValueError("Image data is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image must be 10 MB or smaller.")
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
        with Image.open(io.BytesIO(image_bytes)) as image:
            array = np.asarray(image.convert("RGB"))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("Uploaded file is not a valid image.") from exc
    return get_transform("path", "test")(image=array)["image"].unsqueeze(0)

def embed_image(image_tensor: torch.Tensor, model: torch.nn.Module, device: torch.device) -> np.ndarray:
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1:
        raise ValueError("Expected one image tensor with shape (1, 3, H, W).")
    model.eval()
    with torch.inference_mode():
        output = model(image_tensor.to(device))
    if isinstance(output, (tuple, list)):
        output = output[0]
    if isinstance(output, dict):
        output = output.get("embedding")
    if not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != 1:
        raise ValueError("Embedding model must return a tensor with shape (1, D).")
    embedding = output[0].detach().float().cpu().numpy()
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding model produced non-finite values.")
    return embedding.astype(np.float32, copy=False)

def load_model(path: str, config: dict, device: torch.device) -> torch.nn.Module:
    checkpoint_path = Path(path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a mapping containing model weights.")
    model_config = checkpoint.get("config", {})
    model = EmbeddingGenerator(
        backbone=config.get("backbone", model_config.get("backbone", "efficientnet_b3")),
        embed_dim=int(config.get("embedding_dim", model_config.get("embed_dim", 128))),
        pretrained=False,
    )
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key).removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state)
    return model.to(device).eval()

def display_class_name(name):
    text = str(name)
    if text.startswith("class_") and text[6:].isdigit():
        return CLASS_NAMES.get(int(text[6:]), text)
    return text
