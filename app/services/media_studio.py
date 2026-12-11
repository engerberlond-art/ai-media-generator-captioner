 import base64
import gc
import hashlib
import io
import math
import subprocess
import tempfile
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from google import genai
from google.genai import types
from app.config import (
    OUTPUTS_DIR,
    GEMINI_API_KEY,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VISION_MODEL,
)

try:
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
except ImportError:
    Image = None
    ImageDraw = None
    ImageEnhance = None
    ImageFilter = None

try:
    import imageio.v2 as imageio
    import numpy as np
except ImportError:
    imageio = None
    np = None


class MediaStudioService:
    """Service layer for generating, editing, and captioning media."""

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing. Set it in your .env file.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _aspect_and_quality_to_dimensions(aspect_ratio: str, quality: str = "hd") -> tuple[int, int]:
        # Kept memory-safe for Render Free Tier (512 MB RAM limit)
        base_map = {
            "16:9": (960, 540),
            "9:16": (540, 960),
            "4:3": (800, 600),
            "3:4": (600, 800),
            "1:1": (768, 768),
        }
        w, h = base_map.get(aspect_ratio, (960, 540))
        q = (quality or "hd").lower()
        if q == "standard":
            scale = 0.65
        elif q in ("ultra", "4k"):
            scale = 1.25
        else:
            scale = 1.0

        tw = max(320, int(w * scale))
        th = max(320, int(h * scale))
        tw = tw if tw % 2 == 0 else tw - 1
        th = th if th % 2 == 0 else th - 1
        return tw, th

    def _crop_watermark_and_encode(
        self, raw_bytes: bytes, target_w: int, target_h: int, quality: str = "hd"
    ) -> bytes:
        if Image is None:
            return raw_bytes
        try:
            img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            w, h = img.size
            crop_h = int(h * 0.92)
            cropped = img.crop((0, 0, w, crop_h))
            resized = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
            if ImageEnhance is not None and quality.lower() in ("hd", "ultra", "4k"):
                resized = ImageEnhance.Sharpness(resized).enhance(1.18)
                resized = ImageEnhance.Contrast(resized).enhance(1.05)
            buf = io.BytesIO()
            resized.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
        except Exception:
            return raw_bytes

    def _render_local_procedural_scene(
        self, prompt: str, width: int, height: int
    ) -> bytes:
        """Renders a clean atmospheric scene derived purely from the prompt text without random objects."""
        clean_text = (prompt or "").strip()
        digest = hashlib.sha256(clean_text.encode("utf-8")).digest()

        top_c = (18 + digest[0] % 45, 24 + digest[1] % 55, 42 + digest[2] % 65)
        mid_c = (40 + digest[3] % 130, 55 + digest[4] % 110, 60 + digest[5] % 120)
        bot_c = (16 + digest[6] % 40, 22 + digest[7] % 45, 34 + digest[8] % 55)

        if Image is None or ImageDraw is None:
            raise RuntimeError("Pillow is not installed for local rendering.")

        img = Image.new("RGB", (width, height), top_c)
        draw = ImageDraw.Draw(img, "RGBA")

        for y in range(height):
            t = y / max(1, height - 1)
            if t < 0.58:
                k = t / 0.58
                r = int(top_c[0] + (mid_c[0] - top_c[0]) * k)
                g = int(top_c[1] + (mid_c[1] - top_c[1]) * k)
                b = int(top_c[2] + (mid_c[2] - top_c[2]) * k)
            else:
                k = (t - 0.58) / 0.42
                r = int(mid_c[0] + (bot_c[0] - mid_c[0]) * k)
                g = int(mid_c[1] + (bot_c[1] - mid_c[1]) * k)
                b = int(mid_c[2] + (bot_c[2] - mid_c[2]) * k)
            draw.line([(0, y), (width, y)], fill=(r, g, b, 255))

        horizon_y = int(height * (0.48 + (digest[9] % 22) / 100.0))
        draw.rectangle([0, horizon_y, width, height], fill=(bot_c[0], bot_c[1], bot_c[2], 255))

        if ImageFilter is not None:
            img = img.filter(ImageFilter.SMOOTH)

        buf = io.BytesIO()
        img.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def enhance_prompt(self, prompt: str, quality: str = "hd") -> str:
        quality_hint = {
            "standard": "clean composition, balanced lighting",
            "hd": "high definition, sharp focus, rich textures, cinematic lighting",
            "ultra": "8K ultra-HD photorealistic masterpiece, intricate micro-details, dramatic volumetric lighting, razor-sharp focus",
        }.get((quality or "hd").lower(), "high definition, sharp focus")

        try:
            resp = self.client.models.generate_content(
                model=DEFAULT_VISION_MODEL,
                contents=(
                    "You are an expert AI visual prompt engineer. Convert the user's idea "
                    f"into a sharp, clear, well-framed English prompt ({quality_hint}) with clear "
                    "subject visibility, balanced composition, and no text or watermarks. "
                    "Return ONLY the final English prompt text, nothing else.\n\n"
                    f"User idea: {prompt}"
                ),
            )
            enhanced = (resp.text or "").strip().strip('"')
            return enhanced if enhanced else prompt
        except Exception:
            return prompt

    def generate_image_bytes(
        self, prompt: str, aspect_ratio: str = "16:9", quality: str = "hd"
    ) -> tuple[bytes, str]:
        """Generates clean, watermark-free image bytes with multi-tier fallback resilience."""
        enhanced_prompt = self.enhance_prompt(prompt, quality)
        clear_prompt = (
            f"{enhanced_prompt}. Clear focal subject, crisp details, well-lit composition, "
            "no text, no logos, no watermarks."
        )
        width, height = self._aspect_and_quality_to_dimensions(aspect_ratio, quality)

        image_models: list[str] = []
        for candidate in [DEFAULT_IMAGE_MODEL, "gemini-2.5-flash-image", "gemini-2.0-flash-exp-image-generation"]:
            if candidate and candidate not in image_models:
                image_models.append(candidate)

        for model_name in image_models:
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=clear_prompt,
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                        image_config=types.ImageConfig(
                            aspect_ratio=aspect_ratio,
                        ),
                    ),
                )
                if response.candidates and response.candidates[0].content:
                    for part in response.candidates[0].content.parts:
                        if part.inline_data and part.inline_data.data:
                            return part.inline_data.data, enhanced_prompt
            except Exception:
                pass

        try:
            if hasattr(self.client.models, "generate_images"):
                res = self.client.models.generate_images(
                    model="imagen-3.0-generate-002",
                    prompt=clear_prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        aspect_ratio=aspect_ratio,
                    ),
                )
                if getattr(res, "generated_images", None):
                    img_obj = getattr(res.generated_images[0], "image", None)
                    img_bytes = getattr(img_obj, "image_bytes", None) if img_obj else None
                    if img_bytes:
                        return img_bytes, enhanced_prompt
        except Exception:
            pass

        req_height = int(height / 0.92)
        encoded = urllib.parse.quote(clear_prompt)
        fallback_urls = [
            f"https://image.pollinations.ai/prompt/{encoded}?width={width}&height={req_height}&nologo=true&enhance=false",
            f"https://pollinations.ai/p/{encoded}?width={width}&height={req_height}&nologo=true",
        ]
        for url in fallback_urls:
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 (Create-AI-Studio)"},
                )
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw_img = resp.read()
                    if raw_img and len(raw_img) > 1000:
                        clean_img = self._crop_watermark_and_encode(raw_img, width, height, quality)
                        return clean_img, enhanced_prompt
            except Exception:
                continue

        local_img = self._render_local_procedural_scene(prompt, width, height)
        return local_img, f"{enhanced_prompt} (Rendered directly from prompt)"

    def _generate_distinct_scene_frames(
        self, prompt: str, aspect_ratio: str, quality: str, num_frames: int = 3
    ) -> list[bytes]:
        """Generates multiple distinct frames for a video scene so motion is real across frames, not just camera pan."""
        frames: list[bytes] = []
        base_prompt = self.enhance_prompt(prompt, quality)
        stage_hints = [
            "opening wide establishing shot, early stage of the action, natural motion",
            "mid-action dynamic moment, clear movement and interaction in the scene",
            "evolving continuation shot, shifting light and natural progression of the scene",
        ]
        for idx in range(max(1, num_frames)):
            hint = stage_hints[idx % len(stage_hints)]
            step_prompt = (
                f"{base_prompt}. {hint}. Distinct frame {idx + 1} of {num_frames}, "
                "no text, no watermarks."
            )
            try:
                img_bytes, _ = self.generate_image_bytes(step_prompt, aspect_ratio, quality)
                if img_bytes:
                    frames.append(img_bytes)
            except Exception:
                continue
        return frames

    def generate_image_data_url(
        self, prompt: str, aspect_ratio: str = "16:9", quality: str = "hd"
    ) -> tuple[str, str]:
        img_bytes, enhanced_prompt = self.generate_image_bytes(prompt, aspect_ratio, quality)
        b64 = base64.b64encode(img_bytes).decode("ascii")
        return f"data:image/png;base64,{b64}", enhanced_prompt

    def _synthesize_ambient_wav(self, wav_path: Path, duration_seconds: int, prompt: str) -> None:
        """Synthesizes an audio track shaped by the prompt's mood, energy, rhythm, and text characteristics."""
        sample_rate = 44100
        num_samples = sample_rate * max(1, duration_seconds)
        text = (prompt or "").strip()
        low_text = text.lower()
        words = [w for w in text.split() if w]

        digest = hashlib.sha256(text.encode("utf-8")).digest()
        byte_sum = sum(text.encode("utf-8")) if text else 128

        # Detect energy & texture cues from the prompt text while keeping a unique per-prompt signature
        high_energy_cues = ("fire", "flame", "blaze", "spark", "explosion", "storm", "thunder", "wind", "run", "fast", "نار", "لهيب", "عاصفة", "رعد")
        calm_cues = ("calm", "quiet", "peaceful", "sleep", "soft", "gentle", "night", "هادئ", "ليل", "سكون")
        water_cues = ("water", "drink", "river", "rain", "sea", "ocean", "wave", "ماء", "يشرب", "بحر", "مطر")

        is_high_energy = any(k in low_text for k in high_energy_cues)
        is_calm = any(k in low_text for k in calm_cues)
        has_water = any(k in low_text for k in water_cues)

        base_freq = 95.0 + (digest[0] / 255.0) * 190.0
        if is_calm:
            base_freq = max(85.0, base_freq * 0.78)
        elif is_high_energy:
            base_freq = min(320.0, base_freq * 1.15)

        r1 = 1.0 + ((digest[1] % 13) / 13.0) * 0.4
        r2 = 1.5 + ((digest[2] % 17) / 17.0) * 0.5
        r3 = 2.0 + ((digest[3] % 19) / 19.0) * 0.75
        harmonics = [base_freq, base_freq * r1, base_freq * r2, base_freq * r3]

        crackle_rate = 18.0 if is_high_energy else (5.5 if has_water else (1.8 if is_calm else 6.0 + (digest[4] % 10)))
        pulse_rate = 3.2 if is_high_energy else (0.7 if is_calm else 0.45 + (digest[5] / 255.0) * 1.6)
        level_gain = 0.24 if is_calm else (0.34 if is_high_energy else 0.22 + ((byte_sum % 100) / 100.0) * 0.14)

        note_steps: list[float] = []
        source_bytes = text.encode("utf-8") if text else b"scene"
        for idx, bval in enumerate(source_bytes[:24]):
            step_ratio = 0.8 + ((bval + idx * 5) % 19) / 24.0
            note_steps.append(base_freq * step_ratio)
        if not note_steps:
            note_steps = [base_freq, base_freq * 1.25, base_freq * 1.5]

        phases = [0.0] * len(harmonics)
        lfo_phase = 0.0
        crackle_phase = 0.0
        rng_state = int.from_bytes(digest[8:16], "little") or 1

        with wave.open(str(wav_path), "w") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)

            frames = bytearray()
            inv_sr = 1.0 / sample_rate
            two_pi = 2.0 * math.pi
            prev_noise = 0.0

            for i in range(num_samples):
                t = i * inv_sr
                fade_in = min(1.0, t / 0.25)
                fade_out = min(1.0, max(0.0, (duration_seconds - t) / 0.35))
                env = fade_in * fade_out

                # Deterministic pseudo-random sample for texture
                rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
                raw_rand = ((rng_state >> 33) / 0x7FFFFFFF) - 1.0

                lfo_phase += two_pi * pulse_rate * inv_sr
                crackle_phase += two_pi * crackle_rate * inv_sr

                # Filtered texture shaped by prompt dynamics (crackles/pops/ripples)
                smooth_factor = 0.88 if is_calm else (0.45 if is_high_energy else 0.72)
                prev_noise = smooth_factor * prev_noise + (1.0 - smooth_factor) * raw_rand
                burst_gate = max(0.0, math.sin(crackle_phase)) ** (2.0 if is_high_energy else 4.0)
                texture_sample = prev_noise * burst_gate * (0.55 if is_high_energy else 0.28)

                note_idx = int(t * max(0.6, len(words) * 0.35 + 0.8)) % len(note_steps)
                active_note = note_steps[note_idx]
                pitch_scale = active_note / max(1.0, base_freq)

                mix_l = texture_sample * 0.5
                mix_r = -texture_sample * 0.5
                for h_i, h_freq in enumerate(harmonics):
                    inst_freq = h_freq * pitch_scale * (1.0 + 0.006 * math.sin(lfo_phase * (1.0 + h_i * 0.3)))
                    phases[h_i] = (phases[h_i] + two_pi * inst_freq * inv_sr) % two_pi

                    amp = (1.0 / ((h_i + 1) ** 1.25)) * (0.7 + 0.3 * math.sin(lfo_phase + h_i))
                    s_val = math.sin(phases[h_i])
                    pan = 0.5 + 0.3 * math.sin(lfo_phase * 0.5 + h_i)

                    mix_l += s_val * amp * (1.0 - pan * 0.4)
                    mix_r += s_val * amp * (0.6 + pan * 0.4)

                out_l = max(-0.88, min(0.88, mix_l * level_gain * env))
                out_r = max(-0.88, min(0.88, mix_r * level_gain * env))

                frames.extend(int(out_l * 32767).to_bytes(2, "little", signed=True))
                frames.extend(int(out_r * 32767).to_bytes(2, "little", signed=True))

            wf.writeframes(bytes(frames))

    def _mux_audio_with_ffmpeg(self, silent_mp4: Path, wav_path: Path, final_mp4: Path) -> bool:
        ffmpeg_exe = None
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_exe = "ffmpeg"

        try:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(silent_mp4),
                "-i",
                str(wav_path),
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "44100",
                "-ac",
                "2",
                "-shortest",
                str(final_mp4),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=35)
            return res.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 500
        except Exception:
            return False

    def build_mp4_from_frames(
        self,
        frame_bytes_list: list[bytes],
        aspect_ratio: str = "16:9",
        duration_seconds: int = 5,
        quality: str = "hd",
        prompt: str = "",
        include_audio: bool = True,
    ) -> bytes | None:
        if not frame_bytes_list or Image is None or imageio is None or np is None:
            return None

        # Cap video frame resolution to stay well within 512MB RAM on Render Free Tier
        vid_quality = "standard" if (quality or "hd").lower() in ("ultra", "4k") else quality
        target_w, target_h = self._aspect_and_quality_to_dimensions(aspect_ratio, vid_quality)
        fps = 10 if (quality or "hd").lower() == "standard" else 12

        pil_images: list[Image.Image] = []
        for raw in frame_bytes_list:
            try:
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
                pil_images.append(img)
            except Exception:
                continue

        if not pil_images:
            return None

        duration_seconds = max(1, min(int(duration_seconds), 15))
        total_frames = max(fps * duration_seconds, len(pil_images) * 4)

        p_digest = hashlib.sha256((prompt or "").encode("utf-8")).digest()
        dir_x = -1.0 if (p_digest[0] % 2 == 0) else 1.0
        dir_y = -1.0 if (p_digest[1] % 2 == 0) else 1.0
        motion_speed = 0.35 + (p_digest[2] / 255.0) * 0.75

        tmp_silent = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        silent_path = Path(tmp_silent.name)
        tmp_silent.close()

        tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        wav_path = Path(tmp_wav.name)
        tmp_wav.close()

        tmp_final = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        final_path = Path(tmp_final.name)
        tmp_final.close()

        try:
            writer = imageio.get_writer(str(silent_path), fps=fps, codec="libx264")
            try:
                num_scenes = len(pil_images)
                yy, xx = np.mgrid[0:target_h, 0:target_w].astype(np.float32)
                nx = (xx / max(1.0, float(target_w - 1))) * 2.0 - 1.0
                ny = (yy / max(1.0, float(target_h - 1))) * 2.0 - 1.0
                radial_glow = np.exp(-1.8 * (nx * nx + ny * ny))

                for idx in range(total_frames):
                    progress = idx / max(1, total_frames - 1)
                    t = idx / float(fps)
                    pos = (idx / max(1, total_frames)) * num_scenes
                    scene_idx = min(int(pos), num_scenes - 1)
                    next_idx = (scene_idx + 1) % num_scenes
                    frac = pos - int(pos)

                    zoom = 1.10
                    crop_w = max(64, int(target_w / zoom))
                    crop_h = max(64, int(target_h / zoom))
                    max_x = max(1, target_w - crop_w)
                    max_y = max(1, target_h - crop_h)

                    two_pi = 2.0 * math.pi
                    trav_x = 0.5 + dir_x * (progress - 0.5) * 0.65 + 0.10 * math.sin(two_pi * motion_speed * t)
                    trav_y = 0.5 + dir_y * (progress - 0.5) * 0.45 + 0.07 * math.cos(two_pi * 0.75 * t)

                    left = int(max(0, min(max_x, trav_x * max_x)))
                    top = int(max(0, min(max_y, trav_y * max_y)))

                    img_curr = pil_images[scene_idx].crop((left, top, left + crop_w, top + crop_h)).resize(
                        (target_w, target_h), Image.Resampling.BICUBIC
                    )
                    arr_curr = np.asarray(img_curr, dtype=np.float32)

                    if num_scenes > 1 and frac > 0.68:
                        alpha = max(0.0, min(1.0, (frac - 0.68) / 0.32))
                        img_nxt = pil_images[next_idx].crop((left, top, left + crop_w, top + crop_h)).resize(
                            (target_w, target_h), Image.Resampling.BICUBIC
                        )
                        arr_nxt = np.asarray(img_nxt, dtype=np.float32)
                        blended = arr_curr * (1.0 - alpha) + arr_nxt * alpha
                    else:
                        blended = arr_curr

                    flicker = 0.045 * math.sin(two_pi * (1.4 + motion_speed) * t) + 0.025 * math.cos(two_pi * 3.1 * t)
                    wave_band = 0.03 * np.sin(two_pi * (0.8 * ny + motion_speed * t))
                    dynamic_mult = 1.0 + flicker * radial_glow + wave_band
                    frame_out = np.clip(blended * dynamic_mult[..., None], 0, 255).astype(np.uint8)
                    writer.append_data(frame_out)
            finally:
                writer.close()

            if include_audio:
                self._synthesize_ambient_wav(wav_path, duration_seconds, prompt)
                if self._mux_audio_with_ffmpeg(silent_path, wav_path, final_path):
                    return final_path.read_bytes()

            video_bytes = silent_path.read_bytes()
            return video_bytes if len(video_bytes) > 500 else None
        except Exception:
            return None
        finally:
            pil_images.clear()
            gc.collect()
            for p in (silent_path, wav_path, final_path):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

    def generate_image(self, prompt: str, aspect_ratio: str = "16:9") -> Path:
        image_path = OUTPUTS_DIR / "generated_image.png"
        img_bytes, _ = self.generate_image_bytes(prompt, aspect_ratio, "hd")
        image_path.write_bytes(img_bytes)
        return image_path

    def generate_video(
        self, prompt: str, aspect_ratio: str = "16:9", duration_seconds: int = 5
    ) -> Path:
        out_path = OUTPUTS_DIR / "generated_video_brief.txt"
        resp = self.client.models.generate_content(
            model=DEFAULT_VISION_MODEL,
            contents=(
                f"Create a concise video storyboard and generation brief for: {prompt} "
                f"(aspect ratio {aspect_ratio}, duration {duration_seconds}s)."
            ),
        )
        out_path.write_text(resp.text or "", encoding="utf-8")
        return out_path

    def edit_media(
        self, media_type: str, file_path: Path, edit_instruction: str
    ) -> Path:
        if media_type == "image" and file_path.exists():
            edited_image_path = OUTPUTS_DIR / f"edited_{file_path.stem}.png"
            try:
                image_bytes = file_path.read_bytes()
                mime_type = (
                    "image/png"
                    if file_path.suffix.lower() == ".png"
                    else "image/jpeg"
                )
                response = self.client.models.generate_content(
                    model="gemini-2.5-flash-image",
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        edit_instruction,
                    ],
                    config=types.GenerateContentConfig(
                        response_modalities=["IMAGE"],
                    ),
                )
                if response.candidates and response.candidates[0].content:
                    for part in response.candidates[0].content.parts:
                        if part.inline_data and part.inline_data.data:
                            edited_image_path.write_bytes(part.inline_data.data)
                            return edited_image_path
            except Exception:
                pass

        out_path = OUTPUTS_DIR / f"edited_{media_type}_brief.txt"
        resp = self.client.models.generate_content(
            model=DEFAULT_VISION_MODEL,
            contents=(
                f"Media file: {file_path.name} ({media_type}). "
                f"Provide detailed editing instructions for: {edit_instruction}"
            ),
        )
        out_path.write_text(resp.text or "", encoding="utf-8")
        return out_path

    def caption_media(self, media_path: Path) -> tuple[str, list[str]]:
        contents: list = []
        image_exts = {".png", ".jpg", ".jpeg", ".webp"}

        if media_path.exists() and media_path.suffix.lower() in image_exts:
            mime_type = (
                "image/png"
                if media_path.suffix.lower() == ".png"
                else "image/jpeg"
            )
            contents.append(
                types.Part.from_bytes(
                    data=media_path.read_bytes(), mime_type=mime_type
                )
            )
            contents.append(
                "Analyze this image and generate a concise description and 5 relevant tags. "
                "Format the first line as Description: <text> and the second line as Tags: tag1, tag2, tag3, tag4, tag5."
            )
        else:
            contents.append(
                f"Generate a concise description and 5 relevant tags for media file: {media_path.name}. "
                "Format the first line as Description: <text> and the second line as Tags: tag1, tag2, tag3, tag4, tag5."
            )

        resp = self.client.models.generate_content(
            model=DEFAULT_VISION_MODEL,
            contents=contents,
        )
        text = (resp.text or "").strip()
        description = text
        tags: list[str] = ["media", "ai"]

        for line in text.splitlines():
            low = line.lower().strip()
            if low.startswith("description:"):
                description = line.split(":", 1)[1].strip() or description
            elif low.startswith("tags:"):
                raw_tags = [
                    t.strip() for t in line.split(":", 1)[1].split(",") if t.strip()
                ]
                if raw_tags:
                    tags = raw_tags

        return description, tags
        )
