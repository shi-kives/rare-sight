import logging
from pathlib import Path
from typing import Optional

import torch
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from api.schemas.models import DiagnoseResponse, GatesStatus, SimilarCase
from api.utils import MAX_IMAGE_BYTES, display_class_name, embed_image, preprocess_image
from api.routes.auth import require_user
from src.retrieval.retriever import run_inference
from src.uncertainty.confidence import (
    compute_retrieval_agreement, distance_flag, overall_uncertainty,
)

logger = logging.getLogger("uvicorn")
router = APIRouter(tags=["diagnose"])

def to_static_url(file_path: str, request: Request) -> str:
    if not file_path:
        return ""
    path = Path(file_path).resolve()
    roots = [
        (Path(request.app.state.reference_root).resolve(), "/static/reference/"),
        (Path(request.app.state.upload_root).resolve(), "/static/user-support/"),
    ]
    for root, prefix in roots:
        try:
            return prefix + path.relative_to(root).as_posix()
        except ValueError:
            continue
    return ""

@router.post("/diagnose", response_model=DiagnoseResponse)
async def diagnose(request: Request, file: UploadFile = File(...),
                   modality: Optional[str] = Form("Histopathology"),
                   _user=Depends(require_user)):
    try:
        image_bytes = await file.read(MAX_IMAGE_BYTES + 1)
        if len(image_bytes) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
        try:
            tensor = preprocess_image(image_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state = request.app.state
        if not state.model_loaded or state.prototypes_collection.count() == 0:
            raise HTTPException(status_code=503, detail="Model or prototype index is unavailable.")
        embedding = embed_image(tensor, state.model, state.device)
        raw = run_inference(
            query_emb_np=embedding,
            proto_collection=state.prototypes_collection,
            support_collection=state.support_images_collection,
            n_similar=5,
        )
        raw_prediction = str(raw["prediction"])
        similar_cases = raw.get("similar_cases", [])
        agreement = compute_retrieval_agreement(raw_prediction, similar_cases)
        far = distance_flag(raw["min_distance"], state.ood_distance_threshold)
        uncertainty = overall_uncertainty(
            confidence=float(raw["confidence"]),
            margin=float(raw["margin"]),
            distance_flag=far,
            retrieval_agreement=agreement,
            agrees=raw.get("agrees"),
        )
        class_name = display_class_name(raw_prediction)
        scores = {display_class_name(k): float(v) for k, v in raw["all_class_scores"].items()}
        cases = [
            SimilarCase(
                id=item.get("filename") or item.get("class"),
                image_path=to_static_url(item.get("image_path", ""), request),
                similarity_score=float(item.get("similarity", 0.0)),
                class_name=display_class_name(item.get("class", raw_prediction)),
                dataset=item.get("dataset", "Reference Index"),
                modality="Histopathology",
                confirmed=True,
            )
            for item in similar_cases
        ]
        confidence = float(raw["confidence"])
        level = "HIGH" if confidence >= 0.80 else "MEDIUM" if confidence >= 0.55 else "LOW"
        return DiagnoseResponse(
            prediction=class_name,
            confidence_level=level,
            confidence=confidence,
            agrees=raw.get("agrees"),
            retrieval_agreement=agreement,
            nearest_prototype_distance=float(raw["min_distance"]),
            ood_flag=far,
            uncertainty_level=uncertainty["level"],
            uncertainty_score=int(uncertainty["score"]),
            uncertainty_reasons=uncertainty["reasons"],
            modality="Histopathology",
            embedding=embedding.tolist(),
            gates=GatesStatus(
                similarity_threshold_passed=confidence >= 0.5,
                prototype_dispersion_passed=float(raw["margin"]) >= 0.2,
                ood_status_passed=not far,
            ),
            similar_cases=cases,
            all_class_scores=scores,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Diagnosis failed")
        raise HTTPException(status_code=500, detail="Inference failed. Check API logs.") from exc
    finally:
        await file.close()
