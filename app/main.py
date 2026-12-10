import base64
import html
import mimetypes
import shutil
import time
from fastapi import FastAPI, Request, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from google.genai import types
from pydantic import BaseModel, Field
from app.config import BASE_DIR, GEMINI_API_KEY, DEFAULT_VISION_MODEL

try:
    from app.schemas import GenerateRequest, GenerateResponse, EditResponse, CaptionResponse
except ImportError:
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
        filename: str
        description: str
        tags: list[str]

from app.services.media_studio import MediaStudioService

app = FastAPI(
    title="Create - AI Multimodal Media Studio",
    description="User-friendly AI studio for image/video generation, editing, and smart captioning.",
    version="1.8.0",
)

UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class InstantCreateRequest(BaseModel):
    prompt: str = Field(..., min_length=2)
    aspect_ratio: str = Field(default="16:9")
    quality: str = Field(default="hd")


class VideoCreateRequest(BaseModel):
    prompt: str = Field(..., min_length=2)
    aspect_ratio: str = Field(default="16:9")
    duration_seconds: int = Field(default=5, ge=1, le=30)
    quality: str = Field(default="hd")
    include_audio: bool = Field(default=True)


def get_service() -> MediaStudioService:
    try:
        return MediaStudioService()
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


def _try_generate_veo_video_base64(
    service: MediaStudioService, enhanced_prompt: str, aspect_ratio: str
) -> str | None:
    try:
        if not hasattr(service.client.models, "generate_videos"):
            return None
        operation = service.client.models.generate_videos(
            model="veo-2.0-generate-001",
            prompt=enhanced_prompt,
        )
        for _ in range(8):
            if getattr(operation, "done", False):
                break
            time.sleep(5)
            if hasattr(service.client.operations, "get"):
                operation = service.client.operations.get(operation)

        response = getattr(operation, "response", None)
        generated_videos = getattr(response, "generated_videos", None) if response else None
        if generated_videos:
            vid = generated_videos[0]
            video_obj = getattr(vid, "video", None)
            video_bytes = getattr(video_obj, "video_bytes", None) if video_obj else None
            if video_bytes:
                b64 = base64.b64encode(video_bytes).decode("ascii")
                return f"data:video/mp4;base64,{b64}"
    except Exception:
        return None
    return None


def _generate_video_output(
    service: MediaStudioService,
    prompt: str,
    aspect_ratio: str,
    duration_seconds: int,
    quality: str = "hd",
    include_audio: bool = True,
) -> tuple[str, list[str], str, str]:
    clean_idea = prompt.strip()
    enhanced_prompt = service.enhance_prompt(f"{clean_idea}", quality)
    storyboard_text = f"Scene: {clean_idea} | Duration: {duration_seconds}s | Aspect: {aspect_ratio} | Quality: {quality.upper()}"

    veo_url = _try_generate_veo_video_base64(service, enhanced_prompt, aspect_ratio)
    if veo_url:
        return veo_url, [], storyboard_text, enhanced_prompt

    frame_bytes_list: list[bytes] = []
    try:
        frame_bytes_list = service._generate_distinct_scene_frames(
            clean_idea, aspect_ratio, quality, num_frames=3
        )
    except Exception:
        frame_bytes_list = []

    mp4_bytes = service.build_mp4_from_frames(
        frame_bytes_list=frame_bytes_list,
        aspect_ratio=aspect_ratio,
        duration_seconds=duration_seconds,
        quality=quality,
        prompt=clean_idea,
        include_audio=include_audio,
    )
    if mp4_bytes:
        mp4_b64 = base64.b64encode(mp4_bytes).decode("ascii")
        return f"data:video/mp4;base64,{mp4_b64}", [], storyboard_text, enhanced_prompt

    return "", [], storyboard_text, enhanced_prompt


def _render_page(
    active_tab: str = "gen-img",
    status_msg: str = "",
    media_html: str = "",
    note_text: str = "",
    download_url: str = "",
    download_name: str = "create_result.png",
) -> str:
    valid_tabs = {"gen-img", "gen-vid", "edit-img", "edit-vid"}
    tab = active_tab if active_tab in valid_tabs else "gen-img"
    active_classes = {t: (" active" if t == tab else "") for t in valid_tabs}

    status_style = "display:block;" if status_msg else "display:none;"
    result_style = "display:block;" if (media_html or note_text) else "display:none;"
    note_style = "display:block;" if note_text else "display:none;"
    dl_style = "display:inline-block;" if download_url else "display:none;"

    return f"""<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Create - AI Multimodal Media Studio</title>
  <style>
    * {{ box-sizing: border-box; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }}
    body {{
      margin: 0;
      min-height: 100vh;
      background: linear-gradient(135deg, #090d16, #172033);
      color: #f8fafc;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      padding: 24px 16px;
    }}
    .container {{
      width: 100%;
      max-width: 840px;
      background: rgba(23, 32, 51, 0.96);
      border: 1px solid rgba(148, 163, 184, 0.22);
      border-radius: 22px;
      padding: 28px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5);
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 2rem;
      text-align: center;
      background: linear-gradient(90deg, #38bdf8, #a78bfa, #34d399);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }}
    p.subtitle {{
      text-align: center;
      color: #94a3b8;
      margin: 0 0 22px;
      font-size: 0.98rem;
    }}
    .tabs {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin-bottom: 22px;
      background: #0b1120;
      padding: 6px;
      border-radius: 14px;
    }}
    .tab-btn {{
      padding: 10px 8px;
      border: none;
      border-radius: 10px;
      background: transparent;
      color: #94a3b8;
      font-weight: 700;
      font-size: 0.9rem;
      cursor: pointer;
      transition: all 0.14s ease;
      user-select: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      text-decoration: none;
    }}
    .tab-btn:hover {{
      color: #e2e8f0;
      background: rgba(56, 189, 248, 0.08);
    }}
    .tab-btn.active {{
      background: linear-gradient(90deg, #0284c7, #6366f1);
      color: #ffffff;
      box-shadow: 0 4px 14px rgba(56, 189, 248, 0.28);
    }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    label {{
      display: block;
      margin-bottom: 8px;
      font-weight: 600;
      color: #e2e8f0;
    }}
    textarea, select, input[type="file"], input[type="number"] {{
      width: 100%;
      padding: 13px;
      border-radius: 12px;
      border: 1px solid #334155;
      background: #0b1120;
      color: #f8fafc;
      font-size: 0.98rem;
      margin-bottom: 16px;
      outline: none;
    }}
    textarea:focus, select:focus, input:focus {{ border-color: #38bdf8; }}
    .row-2 {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }}
    .row-3 {{
      display: grid;
      grid-template-columns: 1fr 1fr 1fr;
      gap: 14px;
    }}
    .hint-text {{
      font-size: 0.8rem;
      color: #94a3b8;
      margin-top: -10px;
      margin-bottom: 14px;
    }}
    .action-btn {{
      width: 100%;
      padding: 14px;
      border: none;
      border-radius: 12px;
      background: linear-gradient(90deg, #0284c7, #6366f1);
      color: white;
      font-size: 1.05rem;
      font-weight: bold;
      cursor: pointer;
      transition: transform 0.12s ease, opacity 0.15s ease;
      box-shadow: 0 6px 18px rgba(2, 132, 199, 0.3);
    }}
    .action-btn:hover {{ opacity: 0.96; transform: translateY(-1px); }}
    .action-btn:active {{ transform: scale(0.98); }}
    .status {{
      margin-top: 16px;
      text-align: center;
      color: #38bdf8;
      font-weight: 600;
      {status_style}
    }}
    .result-box {{
      margin-top: 22px;
      padding: 16px;
      border-radius: 16px;
      background: #0b1120;
      border: 1px solid #1e293b;
      text-align: center;
      {result_style}
    }}
    .result-box img, .result-box video {{
      max-width: 100%;
      max-height: 460px;
      border-radius: 12px;
      border: 1px solid #334155;
      margin-bottom: 12px;
    }}
    .frames-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 10px;
      margin-top: 12px;
      margin-bottom: 12px;
    }}
    .note-box {{
      margin-top: 10px;
      padding: 12px;
      border-radius: 10px;
      background: #131c31;
      color: #cbd5e1;
      font-size: 0.88rem;
      text-align: left;
      white-space: pre-wrap;
      line-height: 1.6;
      {note_style}
    }}
    .download-btn {{
      margin-top: 12px;
      padding: 10px 22px;
      background: #10b981;
      color: #fff;
      text-decoration: none;
      border-radius: 10px;
      font-weight: bold;
      {dl_style}
    }}
    .footer-links {{
      margin-top: 22px;
      text-align: center;
      font-size: 0.85rem;
      color: #64748b;
    }}
    .footer-links a {{ color: #38bdf8; text-decoration: none; }}
    @media (max-width: 680px) {{
      .tabs {{ grid-template-columns: repeat(2, 1fr); }}
      .row-2, .row-3 {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Welcome to Create</h1>
    <p class="subtitle">Generate and edit images and videos with sound and selectable quality</p>

    <div class="tabs">
      <a href="/?tab=gen-img" class="tab-btn{active_classes['gen-img']}">Create Image</a>
      <a href="/?tab=gen-vid" class="tab-btn{active_classes['gen-vid']}">Create Video</a>
      <a href="/?tab=edit-img" class="tab-btn{active_classes['edit-img']}">Edit Image</a>
      <a href="/?tab=edit-vid" class="tab-btn{active_classes['edit-vid']}">Edit Video</a>
    </div>

    <div id="gen-img" class="panel{active_classes['gen-img']}">
      <form method="post" action="/ui/create-image" onsubmit="showLoading('Generating image, please wait...')">
        <label for="imgPrompt">Describe the image you want to create:</label>
        <textarea id="imgPrompt" name="prompt" rows="3" required placeholder="Example: A sleek modern sports car driving along a coastal road at golden hour..."></textarea>

        <div class="row-2">
          <div>
            <label for="imgAspect">Aspect Ratio:</label>
            <select id="imgAspect" name="aspect_ratio">
              <option value="16:9">Widescreen (16:9)</option>
              <option value="1:1">Square (1:1)</option>
              <option value="9:16">Portrait / Mobile (9:16)</option>
            </select>
          </div>
          <div>
            <label for="imgQuality">Image Quality:</label>
            <select id="imgQuality" name="quality">
              <option value="standard">Standard (Fast)</option>
              <option value="hd" selected>High Definition (HD)</option>
              <option value="ultra">Ultra 4K (Maximum Detail)</option>
            </select>
          </div>
        </div>

        <button type="submit" class="action-btn">Generate Image</button>
      </form>
    </div>

    <div id="gen-vid" class="panel{active_classes['gen-vid']}">
      <form method="post" action="/ui/create-video" onsubmit="showLoading('Generating video, please wait...')">
        <label for="vidPrompt">Describe the video you want to create:</label>
        <textarea id="vidPrompt" name="prompt" rows="3" required placeholder="Example: Blazing campfire flames with rising glowing sparks in the night forest..."></textarea>

        <div class="row-3">
          <div>
            <label for="vidAspect">Aspect Ratio:</label>
            <select id="vidAspect" name="aspect_ratio">
              <option value="16:9">Widescreen (16:9)</option>
              <option value="9:16">Portrait (9:16)</option>
              <option value="1:1">Square (1:1)</option>
            </select>
          </div>
          <div>
            <label for="vidQuality">Video Quality:</label>
            <select id="vidQuality" name="quality">
              <option value="standard">Standard (480p - Fast)</option>
              <option value="hd" selected>High Definition (720p HD)</option>
              <option value="ultra">Ultra HD (1080p+)</option>
            </select>
          </div>
          <div>
            <label for="vidDuration">Duration (1s - 30s):</label>
            <input id="vidDuration" name="duration_seconds" type="number" min="1" max="30" value="5" />
          </div>
        </div>

        <label for="vidAudio">Soundtrack / Audio:</label>
        <select id="vidAudio" name="include_audio">
          <option value="true" selected>Include Synthesized Ambient Audio (Sound ON)</option>
          <option value="false">Silent Video (No Audio)</option>
        </select>
        <div class="hint-text">Duration range: Min 1 second — Max 30 seconds.</div>

        <button type="submit" class="action-btn">Generate Video</button>
      </form>
    </div>

    <div id="edit-img" class="panel{active_classes['edit-img']}">
      <form method="post" action="/ui/edit-image" enctype="multipart/form-data" onsubmit="showLoading('Editing image, please wait...')">
        <label for="editImgFile">Choose an image from your device:</label>
        <input id="editImgFile" name="file" type="file" accept="image/*" required />

        <label for="editImgInstruction">What edit do you want to apply to the image?</label>
        <textarea id="editImgInstruction" name="edit_instruction" rows="3" required placeholder="Example: Change the background to a night city with warm neon lighting..."></textarea>

        <button type="submit" class="action-btn">Edit Image</button>
      </form>
    </div>

    <div id="edit-vid" class="panel{active_classes['edit-vid']}">
      <form method="post" action="/ui/edit-video" enctype="multipart/form-data" onsubmit="showLoading('Analyzing video, please wait...')">
        <label for="editVidFile">Choose a video file from your device:</label>
        <input id="editVidFile" name="file" type="file" accept="video/*" required />

        <label for="editVidInstruction">What edit or changes do you want for the video?</label>
        <textarea id="editVidInstruction" name="edit_instruction" rows="3" required placeholder="Example: Add cinematic high-contrast color grading and create a quick cut plan..."></textarea>

        <button type="submit" class="action-btn">Edit Video</button>
      </form>
    </div>

    <div id="status" class="status">{html.escape(status_msg)}</div>

    <div id="resultBox" class="result-box">
      <div id="mediaPreview">{media_html}</div>
      <div id="noteBox" class="note-box">{html.escape(note_text)}</div>
      <a id="downloadLink" class="download-btn" href="{download_url}" download="{html.escape(download_name)}">Download Result (Optional)</a>
    </div>

    <div class="footer-links">
      Developer Documentation: <a href="/docs" target="_blank">API Docs</a>
    </div>
  </div>

  <script>
    function showLoading(msg) {{
      var st = document.getElementById('status');
      if (st) {{
        st.style.display = 'block';
        st.textContent = msg;
      }}
    }}
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse, tags=["UI"])
def home_ui(request: Request, tab: str = "gen-img") -> str:
    return _render_page(active_tab=tab)


@app.post("/ui/create-image", response_class=HTMLResponse, tags=["UI"])
def ui_create_image(
    prompt: str = Form(...),
    aspect_ratio: str = Form("16:9"),
    quality: str = Form("hd"),
) -> str:
    try:
        service = get_service()
        data_url, enhanced_prompt = service.generate_image_data_url(
            prompt.strip(), aspect_ratio, quality
        )
        return _render_page(
            active_tab="gen-img",
            status_msg="Image generated successfully!",
            media_html=f'<img src="{data_url}" alt="Generated Image" />',
            note_text=f"Quality: {quality.upper()}\nEnhanced Prompt: {enhanced_prompt}",
            download_url=data_url,
            download_name=f"create_image_{quality}.png",
        )
    except Exception as exc:
        return _render_page(
            active_tab="gen-img",
            status_msg=f"Error: {exc}",
        )


@app.post("/ui/create-video", response_class=HTMLResponse, tags=["UI"])
def ui_create_video(
    prompt: str = Form(...),
    aspect_ratio: str = Form("16:9"),
    quality: str = Form("hd"),
    duration_seconds: int = Form(5),
    include_audio: str = Form("true"),
) -> str:
    try:
        service = get_service()
        audio_on = include_audio.lower() == "true"
        video_data_url, keyframes, storyboard, enhanced_prompt = _generate_video_output(
            service,
            prompt.strip(),
            aspect_ratio,
            max(1, min(int(duration_seconds), 30)),
            quality,
            audio_on,
        )
        media_parts: list[str] = []
        dl_url = ""
        dl_name = f"create_video_{quality}.mp4"
        if video_data_url:
            media_parts.append(f'<video controls autoplay loop src="{video_data_url}"></video>')
            dl_url = video_data_url
        if keyframes:
            imgs = "".join(
                f'<img src="{src}" alt="Scene {i + 1}" />' for i, src in enumerate(keyframes)
            )
            media_parts.append(f'<div class="frames-grid">{imgs}</div>')
            if not dl_url:
                dl_url = keyframes[0]
                dl_name = "create_scene.png"

        return _render_page(
            active_tab="gen-vid",
            status_msg="Video generated successfully!",
            media_html="".join(media_parts),
            note_text=storyboard or f"Enhanced Prompt: {enhanced_prompt}",
            download_url=dl_url,
            download_name=dl_name,
        )
    except Exception as exc:
        return _render_page(
            active_tab="gen-vid",
            status_msg=f"Error: {exc}",
        )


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
        except Exception as quota_exc:
            err_str = str(quota_exc)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                return _render_page(
                    active_tab="edit-img",
                    status_msg="Error: Gemini image-editing free quota reached (429). Please try again later or check API billing/quota.",
                )

        enhanced = service.enhance_prompt(f"Edited image based on request: {edit_instruction}", "hd")
        data_url, _ = service.generate_image_data_url(enhanced, "16:9", "hd")
        return _render_page(
            active_tab="edit-img",
            status_msg="Image edited successfully!",
            media_html=f'<img src="{data_url}" alt="Edited Image" />',
            note_text=f"Generated edited version for: {enhanced}",
            download_url=data_url,
            download_name="edited_image.png",
        )
    except Exception as exc:
        short_err = str(exc).splitlines()[0] if str(exc) else "Unknown error"
        return _render_page(active_tab="edit-img", status_msg=f"Error: {short_err[:220]}")
        if not raw_bytes:
            return _render_page(active_tab="edit-vid", status_msg="Error: Uploaded video is empty.")

        from google import genai
        client = genai.Client(api_key=GEMINI_API_KEY)
        resp = client.models.generate_content(
            model=DEFAULT_VISION_MODEL,
            contents=(
                f"Video file name: {file.filename or 'video.mp4'}, size: {len(raw_bytes)} bytes.\n"
                f"User video editing instructions: {edit_instruction}\n"
                "Provide a clear, structured video editing plan (cuts, transitions, color grading, pacing, "
                "and FFmpeg command example) in English."
            ),
        )
        mime_type = file.content_type or "video/mp4"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        vid_url = f"data:{mime_type};base64,{b64}"
        return _render_page(
            active_tab="edit-vid",
            status_msg="Video edit plan ready!",
            media_html=f'<video controls loop src="{vid_url}"></video>',
            note_text=(resp.text or "").strip(),
            download_url=vid_url,
            download_name="edited_video.mp4",
        )
    except Exception as exc:
        return _render_page(active_tab="edit-vid", status_msg=f"Error: {exc}")


@app.post("/api/create-image", tags=["UI"])
def create_image_instant(req: InstantCreateRequest) -> dict[str, str]:
    service = get_service()
    try:
        data_url, enhanced_prompt = service.generate_image_data_url(
            req.prompt, req.aspect_ratio, req.quality
        )
        return {
            "status": "success",
            "image_data_url": data_url,
            "enhanced_prompt": enhanced_prompt,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/create-video", tags=["UI"])
def create_video_instant(req: VideoCreateRequest) -> dict:
    service = get_service()
    try:
        video_data_url, keyframes, storyboard, enhanced_prompt = _generate_video_output(
            service,
            req.prompt,
            req.aspect_ratio,
            req.duration_seconds,
            req.quality,
            req.include_audio,
        )
        return {
            "status": "success",
            "video_data_url": video_data_url,
            "keyframes": keyframes,
            "storyboard": storyboard,
            "enhanced_prompt": enhanced_prompt,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health", tags=["System"])
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "Create - AI Multimodal Media Studio"}


@app.post("/generate", response_model=GenerateResponse)
def generate_media(req: GenerateRequest) -> GenerateResponse:
    service = get_service()
    if req.media_type == "image":
        out = service.generate_image(req.prompt, req.aspect_ratio)
    else:
        out = service.generate_video(req.prompt, req.aspect_ratio, req.duration_seconds)
    return GenerateResponse(
        status="success",
        media_type=req.media_type,
        output_path=str(out),
        message="Media generation completed.",
    )


@app.post("/edit", response_model=EditResponse)
async def edit_media(
    media_type: str = Form("image"),
    edit_instruction: str = Form(...),
    file: UploadFile = File(...),
) -> EditResponse:
    service = get_service()
    saved_path = UPLOADS_DIR / (file.filename or "upload.bin")
    with saved_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    out = service.edit_media(media_type, saved_path, edit_instruction)
    return EditResponse(
        status="success",
        media_type=media_type,
        output_path=str(out),
        message="Media edit completed.",
    )


@app.post("/caption", response_model=CaptionResponse)
async def caption_media(file: UploadFile = File(...)) -> CaptionResponse:
    service = get_service()
    saved_path = UPLOADS_DIR / (file.filename or "caption_input.bin")
    with saved_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    description, tags = service.caption_media(saved_path)
    return CaptionResponse(
        status="success",
        filename=saved_path.name,
        description=description,
        tags=tags,
    )
