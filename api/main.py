import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import chromadb
import numpy as np
import torch
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.utils import load_model
from api.routes import add_class, auth, diagnose, feedback
from api.routes.auth import require_user
from src.retrieval.index_builder import build_support_index

logger = logging.getLogger("uvicorn")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv(
    "MODEL_PATH",
    PROJECT_ROOT / "results" / "models" / "best_model_efficientnet_b3_run2.pt",
)).resolve()
MODEL_BACKBONE = os.getenv("MODEL_BACKBONE", "efficientnet_b3")
MODEL_CONFIG = {"backbone": MODEL_BACKBONE, "embedding_dim": int(os.getenv("EMBEDDING_DIM", "128"))}
CHROMA_PATH = Path(os.getenv("CHROMA_PERSIST_DIR", PROJECT_ROOT / "chroma_store")).resolve()
REFERENCE_ROOT = PROJECT_ROOT / "data" / "support"
UPLOAD_ROOT = Path(os.getenv(
    "SUPPORT_UPLOAD_ROOT",
    PROJECT_ROOT / "data" / "processed" / "support_images" / "path",
)).resolve()
CLASS_METADATA_PATH = Path(os.getenv("CLASS_METADATA_PATH", PROJECT_ROOT / "data" / "class_metadata.json")).resolve()
STATIC_REFERENCE_ROOT = REFERENCE_ROOT
FRONTEND_ORIGINS = [
    item.strip() for item in os.getenv(
        "FRONTEND_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",") if item.strip()
]

def build_reference_index(model, device, proto_collection, support_collection):
    manifest_path = PROJECT_ROOT / "data" / "support_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Reference manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    class_ids = sorted(int(value) for value in manifest["classes"])
    for class_id in class_ids:
        class_dir = REFERENCE_ROOT / f"class_{class_id}"
        if not class_dir.is_dir() or not any(class_dir.glob("*.png")):
            raise FileNotFoundError(f"Support images missing for class {class_id}: {class_dir}")
    prototypes, supports = build_support_index(
        model=model,
        support_root=str(REFERENCE_ROOT),
        class_names=class_ids,
        modality="path",
        chroma_path=str(CHROMA_PATH),
        dataset_tag="PathMNIST",
        device=device,
    )
    # Preserve the selector and sample IDs when the API refreshes its reference
    # embeddings during startup. The embedding values are still rebuilt from
    # the current checkpoint and the selected class-5 images on disk.
    registration = manifest.get("registration")
    if registration:
        class_name = f"class_{int(registration['class_id'])}"
        prototype_id = f"proto_PathMNIST_{class_name}"
        prototype_row = prototypes.get(ids=[prototype_id], include=["metadatas"])
        if prototype_row.get("ids"):
            metadata = dict(prototype_row["metadatas"][0] or {})
            metadata.update({
                "selection_strategy": str(registration["selection_strategy"]),
                "support_budget": int(registration["support_budget"]),
                "support_sample_ids": ",".join(str(value) for value in registration["selected_sample_ids"]),
            })
            prototypes.update(ids=[prototype_id], metadatas=[metadata])
        records = supports.get(
            where={"$and": [{"dataset": "PathMNIST"}, {"class": class_name}]},
            include=["metadatas"],
        )
        sample_by_filename = {item["file_name"]: item for item in manifest["classes"][str(registration["class_id"])]}
        support_ids, support_metadata = [], []
        for record_id, metadata in zip(records.get("ids", []), records.get("metadatas", [])):
            updated = dict(metadata or {})
            selected_record = sample_by_filename.get(Path(updated.get("image_path", "")).name)
            if selected_record:
                updated.update({
                    "sample_id": str(selected_record["sample_id"]),
                    "selection_strategy": str(registration["selection_strategy"]),
                    "support_budget": int(registration["support_budget"]),
                })
                support_ids.append(record_id)
                support_metadata.append(updated)
        if support_ids:
            supports.update(ids=support_ids, metadatas=support_metadata)

def support_distance_threshold(support_collection):
    records = support_collection.get(
        where={"dataset": "PathMNIST"},
        include=["embeddings", "metadatas"],
    )
    grouped = {}
    for embedding, metadata in zip(records["embeddings"], records["metadatas"]):
        grouped.setdefault(str(metadata["class"]), []).append(np.asarray(embedding, dtype=np.float32))
    distances = []
    for embeddings in grouped.values():
        values = np.stack(embeddings)
        if len(values) < 2:
            continue
        total = values.sum(axis=0)
        loo_centroids = (total[None, :] - values) / (len(values) - 1)
        distances.extend(np.sum((values - loo_centroids) ** 2, axis=1).tolist())
    if not distances:
        raise RuntimeError("Cannot calibrate prototype distance threshold from support images.")
    return float(np.percentile(np.asarray(distances, dtype=np.float64), 95))

@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"EfficientNet-B3 checkpoint not found: {MODEL_PATH}")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint.get("config", {})
    MODEL_CONFIG["backbone"] = checkpoint_config.get("backbone", MODEL_BACKBONE)
    MODEL_CONFIG["embedding_dim"] = int(checkpoint_config.get("embed_dim", MODEL_CONFIG["embedding_dim"]))
    model = load_model(str(MODEL_PATH), MODEL_CONFIG, device)
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    prototypes = client.get_or_create_collection("prototypes", metadata={"hnsw:space": "l2"})
    supports = client.get_or_create_collection("support_images", metadata={"hnsw:space": "l2"})
    # Refresh only the immutable PathMNIST reference rows; user-registered classes remain in the same index.
    build_reference_index(model, device, prototypes, supports)
    app.state.device = device
    app.state.model = model
    app.state.model_loaded = True
    app.state.model_config = dict(MODEL_CONFIG)
    app.state.chroma_client = client
    app.state.prototypes_collection = prototypes
    app.state.support_images_collection = supports
    app.state.chroma_connected = True
    app.state.ood_distance_threshold = support_distance_threshold(supports)
    app.state.upload_root = UPLOAD_ROOT
    app.state.class_metadata_path = CLASS_METADATA_PATH
    app.state.reference_root = REFERENCE_ROOT
    logger.info(
        "RareSight ready: backbone=%s device=%s prototypes=%s supports=%s OOD-p95=%.5f",
        MODEL_CONFIG["backbone"], device, prototypes.count(), supports.count(),
        app.state.ood_distance_threshold,
    )
    yield
    logger.info("RareSight API shutting down")

app = FastAPI(title="RareSight Diagnosis API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
REFERENCE_ROOT.mkdir(parents=True, exist_ok=True)
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/static/reference", StaticFiles(directory=str(REFERENCE_ROOT)), name="reference-images")
app.mount("/static/user-support", StaticFiles(directory=str(UPLOAD_ROOT)), name="user-support-images")
app.include_router(auth.router)
app.include_router(diagnose.router)
app.include_router(feedback.router)
app.include_router(add_class.router)

@app.get("/health")
async def health():
    state = app.state
    collections = {}
    if getattr(state, "chroma_connected", False):
        collections = {
            "prototypes": state.prototypes_collection.count(),
            "support_images": state.support_images_collection.count(),
        }
    healthy = bool(getattr(state, "model_loaded", False) and collections.get("prototypes", 0))
    return {
        "status": "ok" if healthy else "degraded",
        "model_loaded": bool(getattr(state, "model_loaded", False)),
        "backbone": MODEL_CONFIG["backbone"],
        "embedding_dim": MODEL_CONFIG["embedding_dim"],
        "chroma_connected": bool(getattr(state, "chroma_connected", False)),
        "chroma_collections": collections,
        "ood_distance_threshold": getattr(state, "ood_distance_threshold", None),
        "device": str(getattr(state, "device", "cpu")),
    }

@app.get("/classes")
async def list_classes(_user=Depends(require_user)):
    collection = getattr(app.state, "prototypes_collection", None)
    if collection is None:
        return {"classes": []}
    rows = collection.get(include=["documents", "metadatas"])
    names = sorted({str(item) for item in (rows.get("documents") or [])})
    from api.utils import display_class_name
    result = []
    for name in names:
        result.append({"id": name, "name": display_class_name(name)})
    return {"classes": result}

