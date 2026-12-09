import shutil
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from app.config import OUTPUTS_DIR
from app.schemas import MediaGenerationRequest, MediaResponse
from app.services.media_studio import MediaStudioService

app = FastAPI(
    title="AI Multimodal Media Studio",
    description="FastAPI service for media generation, editing, and structured captioning.",
    version="1.0.0",
)

UPLOADS_DIR = OUTPUTS_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def get_service() -> MediaStudioService:
    try:
        return MediaStudioService()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/")
def health_check() -> dict:
    return {"status": "ok", "service": "AI Multimodal Media Studio"}


@app.post("/generate", response_model=MediaResponse)
def generate_media(request: MediaGenerationRequest) -> MediaResponse:
    service = get_service()
    try:
        if request.media_type == "image":
            output_path = service.generate_image(
                prompt=request.prompt,
                aspect_ratio=request.aspect_ratio,
            )
        else:
            output_path = service.generate_video(
                prompt=request.prompt,
                aspect_ratio=request.aspect_ratio,
            )

        description, tags = service.caption_media(output_path)
        return MediaResponse(
            status="success",
            media_type=request.media_type,
            operation="generate",
            output_path=str(output_path),
            description=description,
            tags=tags,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/edit", response_model=MediaResponse)
def edit_media(
    media_type: str = Form(...),
    edit_instruction: str = Form(...),
    file: UploadFile = File(...),
) -> MediaResponse:
    if media_type not in {"image", "video"}:
        raise HTTPException(status_code=400, detail="media_type must be 'image' or 'video'")

    service = get_service()
    saved_upload = UPLOADS_DIR / Path(file.filename or "uploaded_media").name
    try:
        with saved_upload.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        output_path = service.edit_media(
            media_type=media_type,
            file_path=saved_upload,
            edit_instruction=edit_instruction,
        )
        description, tags = service.caption_media(output_path)
        return MediaResponse(
            status="success",
            media_type=media_type,  # type: ignore[arg-type]
            operation="edit",
            output_path=str(output_path),
            description=description,
            tags=tags,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/caption", response_model=MediaResponse)
def caption_media(
    media_type: str = Form(...),
    file: UploadFile = File(...),
) -> MediaResponse:
    if media_type not in {"image", "video"}:
        raise HTTPException(status_code=400, detail="media_type must be 'image' or 'video'")

    service = get_service()
    saved_upload = UPLOADS_DIR / Path(file.filename or "uploaded_media").name
    try:
        with saved_upload.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        description, tags = service.caption_media(saved_upload)
        return MediaResponse(
            status="success",
            media_type=media_type,  # type: ignore[arg-type]
            operation="caption",
            output_path=str(saved_upload),
            description=description,
            tags=tags,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
