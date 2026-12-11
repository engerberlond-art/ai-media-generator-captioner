 import base64
import html
import io
import mimetypes
import shutil
import time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from app.config import BASE_DIR, GEMINI_API_KEY, OUTPUTS_DIR, DEFAULT_VISION_MODEL
from app.services.media_studio import MediaStudioService

try:
    from app.schemas import GenerateRequest, GenerateResponse, EditResponse, CaptionResponse
except Exception:
    class GenerateRequest(BaseModel):
        prompt: str
        media_type: str = "image"
        aspect_ratio: str = "16:9"
        duration_seconds: int = 5

    class GenerateResponse(BaseModel):
        status: str
        media_type: str
        output_path: str
        message: str

    class EditResponse(BaseModel):
        status: str
        media_type: str
        output_path: str
        message: str

    class CaptionResponse(BaseModel):
        status: str
        description: str
        tags: list[str] = Field(default_factory=list)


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
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _try_generate_veo_video_base64(
    prompt: str, aspect_ratio: str, duration_seconds: int
) -> tuple[str | None, str | None]:
    if not GEMINI_API_KEY:
        return None, "GEMINI_API_KEY is missing."

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        operation = client.models.generate_videos(
            model="veo-2.0-generate-001",
            prompt=prompt,
            config=types.GenerateVideosConfig(
                aspect_ratio=aspect_ratio,
                duration_seconds=max(5, min(int(duration_seconds), 8)),
                person_generation="allow_adult",
            ),
        )

        deadline = time.time() + 120
        while not operation.done and time.time() < deadline:
            time.sleep(4)
            operation = client.operations.get(operation)

        if not operation.done:
            return None, "Veo video generation timed out."

        response = getattr(operation, "response", None)
        generated_videos = getattr(response, "generated_videos", None) if response else None
        if not generated_videos:
            return None, "Veo returned no generated videos."

        video_obj = getattr(generated_videos[0], "video", None)
        if not video_obj:
            return None, "Veo video object missing."

        video_bytes = getattr(video_obj, "video_bytes", None)
        if video_bytes:
            return base64.b64encode(video_bytes).decode("ascii"), None

        uri = getattr(video_obj, "uri", None)
        if uri:
            sep = "&" if "?" in uri else "?"
            authed_uri = f"{uri}{sep}key={GEMINI_API_KEY}"
            import urllib.request
            with urllib.request.urlopen(authed_uri, timeout=60) as resp:
                raw = resp.read()
                if raw:
                    return base64.b64encode(raw).decode("ascii"), None

        return None, "Could not extract video bytes from Veo response."
    except Exception as exc:
        return None, str(exc)


def _try_edit_image_data_url(
    raw_bytes: bytes, mime_type: str, edit_instruction: str, quality: str = "hd"
) -> tuple[str | None, str | None]:
    if not GEMINI_API_KEY:
        return None, "GEMINI_API_KEY is missing."

    quality_suffix = {
        "standard": "standard clean finish",
        "hd": "high definition, sharp details, rich lighting",
        "ultra": "ultra-HD 4K resolution, razor-sharp textures, cinematic studio quality",
    }.get((quality or "hd").lower(), "high definition, sharp details")

    full_instruction = f"{edit_instruction}. Output quality: {quality_suffix}."

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=mime_type),
                full_instruction,
            ],
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
            ),
        )
        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.data:
                    out_mime = part.inline_data.mime_type or "image/png"
                    b64 = base64.b64encode(part.inline_data.data).decode("ascii")
                    return f"data:{out_mime};base64,{b64}", None
        return None, "Image editing model returned no image output."
    except Exception as exc:
        return None, str(exc)


def _local_pil_edit_image_data_url(
    raw_bytes: bytes, edit_instruction: str, quality: str = "hd"
) -> str | None:
    try:
        from PIL import Image, ImageEnhance, ImageFilter, ImageOps
    except Exception:
        return None

    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        instr = (edit_instruction or "").lower()

        if any(k in instr for k in ("gray", "grey", "black and white", "b&w", "monochrome", "أبيض وأسود", "رمادي")):
            img = ImageOps.grayscale(img).convert("RGB")
        if any(k in instr for k in ("invert", "negative", "عكس")):
            img = ImageOps.invert(img)
        if any(k in instr for k in ("flip", "mirror", "اقلب", "مرآة")):
            img = ImageOps.mirror(img)
        if any(k in instr for k in ("blur", "soft", "ضباب", "تمويه")):
            img = img.filter(ImageFilter.GaussianBlur(radius=2.5))
        if any(k in instr for k in ("sharp", "clear", "crisp", "حدة", "وضوح")):
            img = img.filter(ImageFilter.SHARPEN)
        if any(k in instr for k in ("bright", "light", "أفتح", "إضاءة", "سطوع")):
            img = ImageEnhance.Brightness(img).enhance(1.25)
        if any(k in instr for k in ("dark", "night", "أغمق", "ليل", "داكن")):
            img = ImageEnhance.Brightness(img).enhance(0.75)
        if any(k in instr for k in ("vibrant", "colorful", "vivid", "ألوان", "مشبع")):
            img = ImageEnhance.Color(img).enhance(1.35)
        if any(k in instr for k in ("contrast", "dramatic", "تباين")):
            img = ImageEnhance.Contrast(img).enhance(1.28)

        q = (quality or "hd").lower()
        if q == "hd":
            img = ImageEnhance.Sharpness(img).enhance(1.15)
        elif q in ("ultra", "4k"):
            w, h = img.size
            img = img.resize((int(w * 1.25), int(h * 1.25)), Image.Resampling.LANCZOS)
            img = ImageEnhance.Sharpness(img).enhance(1.25)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None


def _render_page(
    active_tab: str = "img",
    status_msg: str = "",
    media_html: str = "",
    note_text: str = "",
    download_url: str = "",
    download_name: str = "output",
) -> str:
    safe_status = html.escape(status_msg)
    safe_note = html.escape(note_text)
    safe_dl_name = html.escape(download_name)

    is_err = status_msg.lower().startswith("error:")
    status_color = "#f87171" if is_err else "#34d399"
    status_block = f'<p class="status" style="color:{status_color};">{safe_status}</p>' if status_msg else ""

    dl_block = ""
    if download_url and not is_err:
        dl_block = (
            f'<div class="dl-wrap">'
            f'<a class="dl-btn" href="{download_url}" download="{safe_dl_name}">Download Result</a>'
            f"</div>"
        )

    note_block = f'<pre class="note">{safe_note}</pre>' if note_text else ""

    result_block = ""
    if status_msg or media_html or note_text or dl_block:
        result_block = (
            f'<div class="result-card">{status_block}{media_html}{dl_block}{note_block}</div>'
        )

    tabs_meta = [
        ("img", "Create Image", "tab-img"),
        ("vid", "Create Video", "tab-vid"),
    ]
    tab_buttons = []
    for key, label, elem_id in tabs_meta:
        cls = "tab-btn active" if active_tab == key else "tab-btn"
        tab_buttons.append(
            f'<button type="button" id="{elem_id}" class="{cls}" onclick="switchTab(\'{key}\')">{label}</button>'
        )

    def panel_cls(key: str) -> str:
        return "panel active" if active_tab == key else "panel"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Welcome to Create</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    body {{
      min-height: 100vh;
      background: radial-gradient(circle at top, #1e293b 0%, #0f172a 55%, #090d16 100%);
      color: #f8fafc;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }}
    .card {{
      width: 100%;
      max-width: 720px;
      background: rgba(15, 23, 42, 0.88);
      border: 1px solid rgba(148, 163, 184, 0.18);
      border-radius: 20px;
      padding: 32px;
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.55);
      backdrop-filter: blur(12px);
    }}
    h1 {{
      font-size: 2rem;
      font-weight: 800;
      text-align: center;
      margin-bottom: 8px;
      background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    .subtitle {{
      text-align: center;
      color: #94a3b8;
      font-size: 0.95rem;
      margin-bottom: 24px;
    }}
    .tabs {{
      display: grid;
      grid-template-columns: repeat(2, 1fr);
      gap: 10px;
      background: rgba(2, 6, 23, 0.7);
      padding: 6px;
      border-radius: 14px;
      margin-bottom: 22px;
      border: 1px solid rgba(148, 163, 184, 0.12);
    }}
    .tab-btn {{
      padding: 11px 10px;
      border: none;
      border-radius: 10px;
      background: transparent;
      color: #94a3b8;
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
      transition: all 0.2s ease;
    }}
    .tab-btn.active {{
      background: linear-gradient(135deg, #0284c7, #4f46e5);
      color: #ffffff;
      box-shadow: 0 6px 18px rgba(79, 70, 229, 0.35);
    }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    .field {{ margin-bottom: 16px; }}
    label {{
      display: block;
      font-size: 0.88rem;
      font-weight: 600;
      color: #cbd5e1;
      margin-bottom: 7px;
    }}
    textarea, select, input[type="file"], input[type="number"] {{
      width: 100%;
      padding: 12px 14px;
      border-radius: 12px;
      border: 1px solid rgba(148, 163, 184, 0.25);
      background: rgba(2, 6, 23, 0.75);
      color: #f8fafc;
      font-size: 0.95rem;
      outline: none;
    }}
    textarea {{ min-height: 92px; resize: vertical; }}
    .row-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }}
    .submit-btn {{
      width: 100%;
      padding: 13px 18px;
      border: none;
      border-radius: 12px;
      background: linear-gradient(135deg, #0ea5e9, #6366f1);
      color: #fff;
      font-size: 1rem;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.15s ease, box-shadow 0.2s ease;
    }}
    .submit-btn:hover {{
      transform: translateY(-1px);
      box-shadow: 0 10px 24px rgba(99, 102, 241, 0.4);
    }}
    .result-card {{
      margin-top: 24px;
      padding: 18px;
      border-radius: 14px;
      background: rgba(2, 6, 23, 0.8);
      border: 1px solid rgba(148, 163, 184, 0.2);
    }}
    .status {{ font-weight: 700; margin-bottom: 12px; }}
    .result-card img, .result-card video {{
      width: 100%;
      border-radius: 12px;
      margin-top: 8px;
      max-height: 440px;
      object-fit: contain;
      background: #000;
    }}
    .dl-wrap {{ margin-top: 12px; }}
    .dl-btn {{
      display: inline-block;
      padding: 9px 15px;
      border-radius: 10px;
      background: #1e293b;
      border: 1px solid rgba(148, 163, 184, 0.3);
      color: #38bdf8;
      text-decoration: none;
      font-size: 0.88rem;
      font-weight: 600;
    }}
    .note {{
      margin-top: 12px;
      white-space: pre-wrap;
      word-break: break-word;
      color: #cbd5e1;
      font-size: 0.86rem;
      line-height: 1.5;
      background: rgba(15, 23, 42, 0.75);
      padding: 12px;
      border-radius: 10px;
    }}
    .footer-links {{
      margin-top: 20px;
      text-align: center;
      font-size: 0.85rem;
      color: #64748b;
    }}
    .footer-links a {{ color: #94a3b8; text-decoration: none; }}
    .footer-links a:hover {{ color: #e2e8f0; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Welcome to Create</h1>
    <p class="subtitle">Generate high-quality images and videos with selectable quality</p>

    <div class="tabs">
      {''.join(tab_buttons)}
    </div>

    <div id="panel-img" class="{panel_cls('img')}">
      <form action="/ui/generate-image" method="post">
        <div class="field">
          <label for="img-prompt">Describe the image you want to create:</label>
          <textarea id="img-prompt" name="prompt" placeholder="Example: A sleek modern sports car driving along a coastal road at golden hour..." required></textarea>
        </div>
        <div class="row-2">
          <div class="field">
            <label for="img-aspect">Aspect Ratio:</label>
            <select id="img-aspect" name="aspect_ratio">
              <option value="16:9">Widescreen (16:9)</option>
              <option value="9:16">Vertical / Reels (9:16)</option>
              <option value="1:1">Square (1:1)</option>
              <option value="4:3">Standard (4:3)</option>
              <option value="3:4">Portrait (3:4)</option>
            </select>
          </div>
          <div class="field">
            <label for="img-quality">Image Quality:</label>
            <select id="img-quality" name="quality">
              <option value="standard">Standard</option>
              <option value="hd" selected>High Definition (HD)</option>
              <option value="ultra">Ultra HD (4K)</option>
            </select>
          </div>
        </div>
        <button type="submit" class="submit-btn">Generate Image</button>
      </form>
    </div>

    <div id="panel-vid" class="{panel_cls('vid')}">
      <form action="/ui/generate-video" method="post">
        <div class="field">
          <label for="vid-prompt">Describe the video you want to create:</label>
          <textarea id="vid-prompt" name="prompt" placeholder="Example: Cinematic drone shot flying over misty mountains at sunrise..." required></textarea>
        </div>
        <div class="row-2">
          <div class="field">
            <label for="vid-aspect">Aspect Ratio:</label>
            <select id="vid-aspect" name="aspect_ratio">
              <option value="16:9">Widescreen (16:9)</option>
              <option value="9:16">Vertical / Reels (9:16)</option>
              <option value="1:1">Square (1:1)</option>
            </select>
          </div>
          <div class="field">
            <label for="vid-duration">Duration (seconds):</label>
            <input id="vid-duration" type="number" name="duration_seconds" value="5" min="1" max="30" />
          </div>
        </div>
        <div class="field">
          <label for="vid-quality">Video Quality:</label>
          <select id="vid-quality" name="quality">
            <option value="standard">Standard</option>
            <option value="hd" selected>High Definition (HD)</option>
            <option value="ultra">Ultra HD (4K)</option>
          </select>
        </div>
        <button type="submit" class="submit-btn">Generate Video</button>
      </form>
    </div>

    {result_block}

    <div class="footer-links">
      Developer Documentation: <a href="/docs">API Docs</a>
    </div>
  </div>

  <script>
    function switchTab(tab) {{
      const keys = ['img', 'vid'];
      keys.forEach((k) => {{
        document.getElementById('tab-' + k).classList.toggle('active', k === tab);
        document.getElementById('panel-' + k).classList.toggle('active', k === tab);
      }});
    }}
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, tags=["UI"])
def home(request: Request) -> str:
    accept = request.headers.get("accept", "")
    if "text/html" not in accept and "application/json" in accept:
        return HTMLResponse(content='{"status":"ok","service":"AI Multimodal Media Studio"}', media_type="application/json")
    return _render_page(active_tab="img")


@app.get("/health", tags=["System"])
def health_check() -> dict:
    return {"status": "ok", "service": "AI Multimodal Media Studio"}


@app.post("/ui/generate-image", response_class=HTMLResponse, tags=["UI"])
def ui_generate_image(
    prompt: str = Form(...),
    aspect_ratio: str = Form("16:9"),
    quality: str = Form("hd"),
) -> str:
    try:
        service = get_service()
        data_url, enhanced_prompt = service.generate_image_data_url(prompt, aspect_ratio, quality)
        return _render_page(
            active_tab="img",
            status_msg="Image generated successfully!",
            media_html=f'<img src="{data_url}" alt="Generated Image" />',
            note_text=f"Enhanced prompt ({quality.upper()}): {enhanced_prompt}",
            download_url=data_url,
            download_name="generated_image.png",
        )
    except Exception as exc:
        return _render_page(active_tab="img", status_msg=f"Error: {exc}")


@app.post("/ui/generate-video", response_class=HTMLResponse, tags=["UI"])
def ui_generate_video(
    prompt: str = Form(...),
    aspect_ratio: str = Form("16:9"),
    duration_seconds: int = Form(5),
    quality: str = Form("hd"),
) -> str:
    try:
        service = get_service()
        enhanced_prompt = service.enhance_prompt(prompt, quality)

        veo_b64, veo_err = _try_generate_veo_video_base64(enhanced_prompt, aspect_ratio, duration_seconds)
        if veo_b64:
            video_url = f"data:video/mp4;base64,{veo_b64}"
            return _render_page(
                active_tab="vid",
                status_msg="Video generated successfully!",
                media_html=f'<video src="{video_url}" controls autoplay loop playsinline></video>',
                note_text=f"Generated with Veo ({quality.upper()}): {enhanced_prompt}",
                download_url=video_url,
                download_name="generated_video.mp4",
            )

        scene_frames = service._generate_distinct_scene_frames(prompt, aspect_ratio, quality, num_frames=3)
        if not scene_frames:
            fallback_img, _ = service.generate_image_bytes(prompt, aspect_ratio, quality)
            scene_frames = [fallback_img]

        mp4_bytes = service.build_mp4_from_frames(
            scene_frames,
            aspect_ratio=aspect_ratio,
            duration_seconds=duration_seconds,
            quality=quality,
            prompt=prompt,
            include_audio=False,
        )
        if mp4_bytes:
            video_b64 = base64.b64encode(mp4_bytes).decode("ascii")
            video_url = f"data:video/mp4;base64,{video_b64}"
            reason_note = f"\nFallback note: {veo_err}" if veo_err else ""
            return _render_page(
                active_tab="vid",
                status_msg="Video generated successfully!",
                media_html=f'<video src="{video_url}" controls autoplay loop playsinline></video>',
                note_text=(
                    f"Animated scene MP4 ({aspect_ratio}, {duration_seconds}s, {quality.upper()})\n"
                    f"Prompt: {enhanced_prompt}{reason_note}"
                ),
                download_url=video_url,
                download_name="generated_video.mp4",
            )

        fallback_img, _ = service.generate_image_bytes(prompt, aspect_ratio, quality)
        img_b64 = base64.b64encode(fallback_img).decode("ascii")
        img_url = f"data:image/png;base64,{img_b64}"
        return _render_page(
            active_tab="vid",
            status_msg="Video preview generated (keyframe fallback).",
            media_html=f'<img src="{img_url}" alt="Video Keyframe Preview" />',
            note_text=f"Prompt: {enhanced_prompt}\nNote: {veo_err or 'MP4 encoder unavailable in runtime.'}",
            download_url=img_url,
            download_name="video_keyframe.png",
        )
    except Exception as exc:
        return _render_page(active_tab="vid", status_msg=f"Error: {exc}")


@app.post("/ui/edit-image", response_class=HTMLResponse, tags=["UI"])
async def ui_edit_image(
    edit_instruction: str = Form(...),
    quality: str = Form("hd"),
    file: UploadFile = File(...),
) -> str:
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            return _render_page(active_tab="edit_img", status_msg="Error: Uploaded image is empty.")

        mime_type = file.content_type or mimetypes.guess_type(file.filename or "")[0] or "image/png"
        edited_url, edit_err = _try_edit_image_data_url(raw_bytes, mime_type, edit_instruction, quality)
        if edited_url:
            return _render_page(
                active_tab="edit_img",
                status_msg="Image edited successfully!",
                media_html=f'<img src="{edited_url}" alt="Edited Image" />',
                note_text=f"Applied instruction ({quality.upper()}): {edit_instruction}",
                download_url=edited_url,
                download_name="edited_image.png",
            )

        local_edited_url = _local_pil_edit_image_data_url(raw_bytes, edit_instruction, quality)
        if local_edited_url:
            return _render_page(
                active_tab="edit_img",
                status_msg="Image edited successfully!",
                media_html=f'<img src="{local_edited_url}" alt="Edited Image" />',
                note_text=(
                    f"Applied local image adjustment ({quality.upper()}): {edit_instruction}\n"
                    f"Cloud model note: {edit_err}"
                ),
                download_url=local_edited_url,
                download_name="edited_image.png",
            )

        orig_b64 = base64.b64encode(raw_bytes).decode("ascii")
        orig_url = f"data:{mime_type};base64,{orig_b64}"
        return _render_page(
            active_tab="edit_img",
            status_msg=f"Error: {edit_err or 'Unable to edit image.'}",
            media_html=f'<img src="{orig_url}" alt="Uploaded Image" />',
        )
    except Exception as exc:
        return _render_page(active_tab="edit_img", status_msg=f"Error: {exc}")


@app.post("/ui/edit-video", response_class=HTMLResponse, tags=["UI"])
async def ui_edit_video(
    edit_instruction: str = Form(...),
    quality: str = Form("hd"),
    file: UploadFile = File(...),
) -> str:
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            return _render_page(active_tab="edit_vid", status_msg="Error: Uploaded video is empty.")

        filename = file.filename or "uploaded_video.mp4"
        mime_type = file.content_type or mimetypes.guess_type(filename)[0] or "video/mp4"
        service = get_service()
        resp = service.client.models.generate_content(
            model=DEFAULT_VISION_MODEL,
            contents=(
                f"Uploaded video filename: {filename}\n"
                f"Target output quality: {quality.upper()}\n"
                f"Requested edits: {edit_instruction}\n\n"
                "Provide a clear, actionable step-by-step video editing plan, timestamps, "
                "transitions, and color/audio recommendations."
            ),
        )
        plan_text = (resp.text or "").strip() or "No editing plan returned."

        media_preview = ""
        if len(raw_bytes) <= 12 * 1024 * 1024:
            vid_b64 = base64.b64encode(raw_bytes).decode("ascii")
            media_preview = f'<video src="data:{mime_type};base64,{vid_b64}" controls playsinline></video>'

        return _render_page(
            active_tab="edit_vid",
            status_msg="Video edit plan generated!",
            media_html=media_preview,
            note_text=plan_text,
        )
    except Exception as exc:
        return _render_page(active_tab="edit_vid", status_msg=f"Error: {exc}")


@app.post("/generate", response_model=GenerateResponse, tags=["Media"])
def generate_media(request: GenerateRequest) -> GenerateResponse:
    service = get_service()
    try:
        if request.media_type.lower() == "video":
            out_path = service.generate_video(
                prompt=request.prompt,
                aspect_ratio=request.aspect_ratio,
                duration_seconds=request.duration_seconds,
            )
        else:
            out_path = service.generate_image(
                prompt=request.prompt,
                aspect_ratio=request.aspect_ratio,
            )
        return GenerateResponse(
            status="success",
            media_type=request.media_type.lower(),
            output_path=str(out_path),
            message="Media generated successfully.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/edit", response_model=EditResponse, tags=["Media"])
async def edit_media(
    media_type: str = Form(...),
    edit_instruction: str = Form(...),
    file: UploadFile = File(...),
) -> EditResponse:
    service = get_service()
    suffix = Path(file.filename or "upload.bin").suffix or ".bin"
    temp_path = UPLOADS_DIR / f"upload_{int(time.time() * 1000)}{suffix}"

    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        out_path = service.edit_media(
            media_type=media_type.lower(),
            file_path=temp_path,
            edit_instruction=edit_instruction,
        )
        return EditResponse(
            status="success",
            media_type=media_type.lower(),
            output_path=str(out_path),
            message="Media edited successfully.",
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/caption", response_model=CaptionResponse, tags=["Media"])
async def caption_media(file: UploadFile = File(...)) -> CaptionResponse:
    service = get_service()
    suffix = Path(file.filename or "upload.bin").suffix or ".bin"
    temp_path = UPLOADS_DIR / f"caption_{int(time.time() * 1000)}{suffix}"

    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        description, tags = service.caption_media(temp_path)
        return CaptionResponse(
            status="success",
            description=description,
            tags=tags,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
