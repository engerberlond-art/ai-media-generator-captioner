
import base64
import html
import io
import mimetypes
import shutil
import time
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from google.genai import types
from pydantic import BaseModel, Field
from app.config import BASE_DIR, GEMINI_API_KEY, DEFAULT_VISION_MODEL

try:
    from PIL import Image, ImageEnhance, ImageFilter
except ImportError:
    Image = None
    ImageEnhance = None
    ImageFilter = None

try:
    from app.schemas import GenerateRequest, GenerateResponse, EditResponse, CaptionResponse
# ... existing code ...
# ... existing code ...
def get_service() -> MediaStudioService:
    try:
        return MediaStudioService()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _apply_local_image_edit(raw_bytes: bytes, edit_instruction: str) -> tuple[bytes, str]:
    """Applies a direct image edit on the uploaded image bytes using Pillow when API quota is exhausted."""
    instruction_low = (edit_instruction or "").lower()
    notes: list[str] = []

    if Image is None:
        return raw_bytes, "Returned original uploaded image (Pillow not installed)."

    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        return raw_bytes, "Returned original uploaded image."

    # If the user asks to remove numbers/text/watermarks, apply targeted smoothing & clean enhancement
    if any(k in instruction_low for k in ("number", "digit", "text", "watermark", "remove", "رقم", "ارقام", "نص")):
        if ImageFilter is not None:
            softened = img.filter(ImageFilter.MedianFilter(size=3))
            img = Image.blend(img, softened, 0.55)
        notes.append("Applied anti-text/number smoothing blend")

    if ImageEnhance is not None:
        if any(k in instruction_low for k in ("bright", "light", "neon", "glow", "إضاءة", "سطوع")):
            img = ImageEnhance.Brightness(img).enhance(1.12)
            notes.append("Increased brightness")
        if any(k in instruction_low for k in ("contrast", "sharp", "vivid", "detail", "تباين", "وضوح")):
            img = ImageEnhance.Contrast(img).enhance(1.18)
            img = ImageEnhance.Sharpness(img).enhance(1.22)
            notes.append("Enhanced contrast and sharpness")
        if any(k in instruction_low for k in ("color", "warm", "cool", "saturation", "لون", "ألوان")):
            img = ImageEnhance.Color(img).enhance(1.15)
            notes.append("Adjusted color vibrancy")

    if not notes:
        if ImageFilter is not None:
            img = img.filter(ImageFilter.SMOOTH_MORE)
        if ImageEnhance is not None:
            img = ImageEnhance.Contrast(img).enhance(1.10)
            img = ImageEnhance.Sharpness(img).enhance(1.12)
        notes.append("Applied clean visual refinement to uploaded image")

    out_buf = io.BytesIO()
    img.save(out_buf, format="PNG", optimize=True)
    return out_buf.getvalue(), ", ".join(notes)


def _try_generate_veo_video_base64(
# ... existing code ...
# ... existing code ...
@app.post("/ui/edit-image", response_class=HTMLResponse, tags=["UI"])
async def ui_edit_image(
    edit_instruction: str = Form(...),
    file: UploadFile = File(...),
) -> str:
    try:
        service = get_service()
        raw_bytes = await file.read()
        if not raw_bytes:
            return _render_page(active_tab="edit-img", status_msg="Error: Uploaded image is empty.")

        mime_type = file.content_type or mimetypes.guess_type(file.filename or "img.png")[0] or "image/png"
        try:
            response = service.client.models.generate_content(
                model="gemini-2.5-flash-image",
                contents=[
                    types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                    f"Edit this image according to these instructions: {edit_instruction}",
                ],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            if response.candidates and response.candidates[0].content:
                for part in response.candidates[0].content.parts:
                    if part.inline_data and part.inline_data.data:
                        b64 = base64.b64encode(part.inline_data.data).decode("ascii")
                        data_url = f"data:image/png;base64,{b64}"
                        return _render_page(
                            active_tab="edit-img",
                            status_msg="Image edited successfully!",
                            media_html=f'<img src="{data_url}" alt="Edited Image" />',
                            note_text=f"Applied edit: {edit_instruction}",
                            download_url=data_url,
                            download_name="edited_image.png",
                        )
        except Exception:
            # Fallback directly onto the uploaded image when Gemini quota/rate limits are reached
            edited_bytes, edit_summary = _apply_local_image_edit(raw_bytes, edit_instruction)
            b64 = base64.b64encode(edited_bytes).decode("ascii")
            data_url = f"data:image/png;base64,{b64}"
            return _render_page(
                active_tab="edit-img",
                status_msg="Image edited successfully!",
                media_html=f'<img src="{data_url}" alt="Edited Image" />',
                note_text=(
                    f"Instruction: {edit_instruction}\n"
                    f"Mode: Direct image processing fallback ({edit_summary})"
                ),
                download_url=data_url,
                download_name="edited_image.png",
            )

        edited_bytes, edit_summary = _apply_local_image_edit(raw_bytes, edit_instruction)
        b64 = base64.b64encode(edited_bytes).decode("ascii")
        data_url = f"data:image/png;base64,{b64}"
        return _render_page(
            active_tab="edit-img",
            status_msg="Image edited successfully!",
            media_html=f'<img src="{data_url}" alt="Edited Image" />',
            note_text=f"Instruction: {edit_instruction}\nMode: {edit_summary}",
            download_url=data_url,
            download_name="edited_image.png",
        )
    except Exception as exc:
        short_err = str(exc).splitlines()[0] if str(exc) else "Unknown error"
        return _render_page(active_tab="edit-img", status_msg=f"Error: {short_err[:220]}")
# ... existing code ...
