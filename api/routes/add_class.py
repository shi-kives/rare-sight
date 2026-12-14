import io
import json
import logging
import re
import shutil
from pathlib import Path
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from api.schemas.models import AddClassResponse
from api.utils import MAX_IMAGE_BYTES, display_class_name, embed_image, preprocess_image
from api.routes.auth import require_user

logger = logging.getLogger("uvicorn")
router = APIRouter(tags=["add_class"])
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_SUPPORT_IMAGES = 50
MIN_SUPPORT_IMAGES = 5

def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_-")[:80]
    if not slug:
        raise HTTPException(status_code=400, detail="Class name must contain letters or numbers.")
    return slug

@router.post("/add_class", response_model=AddClassResponse)
async def add_new_class(
    request: Request,
    class_name: str = Form(...),
    description: Optional[str] = Form(None),
    modality: Optional[str] = Form("Histopathology"),
    images: List[UploadFile] = File(...),
    _user=Depends(require_user),
):
    clean_name = class_name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Class name cannot be empty.")
    if modality and not any(token in modality.lower() for token in ("path", "hist")):
        raise HTTPException(status_code=422, detail="This checkpoint supports histopathology images only.")
    if not MIN_SUPPORT_IMAGES <= len(images) <= MAX_SUPPORT_IMAGES:
        raise HTTPException(
            status_code=422,
            detail="Upload between 5 and 50 support images for a new class.",
        )
    state = request.app.state
    if not state.model_loaded or state.prototypes_collection is None or state.support_images_collection is None:
        raise HTTPException(status_code=503, detail="Model and Chroma index must be ready before class registration.")
    slug = safe_slug(clean_name)
    target_dir = Path(state.upload_root) / slug
    inserted_proto = []
    inserted_support = []
    saved = []
    try:
        existing = state.prototypes_collection.get(include=["documents"])
        existing_names = set()
        for value in (existing.get("documents") or []):
            value = str(value).strip()
            display = display_class_name(value).strip()
            existing_names.update({value.casefold(), display.casefold(),
                                   safe_slug(value).casefold(), safe_slug(display).casefold()})
        if clean_name.casefold() in existing_names or slug.casefold() in existing_names:
            raise HTTPException(status_code=409, detail="This class is already registered.")
        if target_dir.exists():
            raise HTTPException(status_code=409, detail="A support-image directory for this class already exists.")
        contents, embeddings, suffixes = [], [], []
        for i, upload in enumerate(images):
            suffix = Path(upload.filename or "image.jpg").suffix.lower() or ".jpg"
            if suffix not in ALLOWED_SUFFIXES:
                raise HTTPException(status_code=415, detail="Images must be JPG, PNG, or WEBP.")
            data = await upload.read(MAX_IMAGE_BYTES + 1)
            if not data:
                raise HTTPException(status_code=400, detail=f"Image {i+1} is empty.")
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Each image must be 10 MB or smaller.")
            try:
                tensor = preprocess_image(data)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Image {i+1}: {exc}") from exc
            contents.append(data)
            suffixes.append(suffix)
            embeddings.append(embed_image(tensor, state.model, state.device))
        vectors = np.stack(embeddings).astype(np.float32)
        prototype = vectors.mean(axis=0).astype(np.float32)
        target_dir.mkdir(parents=True, exist_ok=False)
        for i, (data, suffix) in enumerate(zip(contents, suffixes)):
            dest = target_dir / f"{slug}_{i:04d}{suffix}"
            dest.write_bytes(data)
            saved.append(dest)
        proto_id = f"proto_UserDefined_{slug}"
        state.prototypes_collection.upsert(
            ids=[proto_id],
            embeddings=[prototype.tolist()],
            documents=[clean_name],
            metadatas=[{"class": clean_name, "slug": slug, "dataset": "UserDefined", "n_support": len(saved)}],
        )
        inserted_proto.append(proto_id)
        support_ids = [f"support_UserDefined_{slug}_{i:04d}" for i in range(len(saved))]
        state.support_images_collection.upsert(
            ids=support_ids,
            embeddings=vectors.tolist(),
            documents=[clean_name] * len(saved),
            metadatas=[
                {"class": clean_name, "slug": slug, "dataset": "UserDefined",
                 "image_path": str(path.resolve()), "filename": path.name, "index": i}
                for i, path in enumerate(saved)
            ],
        )
        inserted_support.extend(support_ids)
        if description and description.strip():
            metadata_path = Path(request.app.state.class_metadata_path)
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
            metadata[clean_name] = {"description": description.strip(), "modality": "path"}
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return AddClassResponse(
            class_name=clean_name,
            support_images_added=len(saved),
            finetuned=False,
            message=f"Prototype registered using {len(saved)} support images; model weights were not fine-tuned.",
            saved_to=str(target_dir),
        )
    except HTTPException:
        if inserted_proto:
            state.prototypes_collection.delete(ids=inserted_proto)
        if inserted_support:
            state.support_images_collection.delete(ids=inserted_support)
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        raise
    except Exception as exc:
        if inserted_proto:
            state.prototypes_collection.delete(ids=inserted_proto)
        if inserted_support:
            state.support_images_collection.delete(ids=inserted_support)
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        logger.exception("Class registration failed")
        raise HTTPException(status_code=500, detail="Class registration failed. Check API logs.") from exc
    finally:
        for upload in images:
            await upload.close()
