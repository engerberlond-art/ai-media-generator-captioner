 import json
from pathlib import Path
from typing import List, Tuple

from google import genai
from google.genai import types

from app.config import (
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VIDEO_MODEL,
    DEFAULT_VISION_MODEL,
    GEMINI_API_KEY,
    OUTPUTS_DIR,
)


class MediaStudioService:
    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing. Set it in your .env file.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    def generate_image(self, prompt: str, aspect_ratio: str = "16:9") -> Path:
        try:
            response = self.client.models.generate_images(
                model=DEFAULT_IMAGE_MODEL,
                prompt=prompt,
                config=types.GenerateImagesConfig(
                    number_of_images=1,
                    aspect_ratio=aspect_ratio,
                ),
            )
            generated_image = response.generated_images[0]
            output_file = OUTPUTS_DIR / "generated_image.png"
            generated_image.image.save(output_file)
            return output_file
        except Exception as exc:
            output_file = OUTPUTS_DIR / "generated_image_brief.txt"
            result = self.client.models.generate_content(
                model=DEFAULT_VISION_MODEL,
                contents=[
                    f"Create a detailed AgriTech visual prompt, composition guide, and lighting brief for aspect ratio {aspect_ratio}: {prompt}"
                ],
            )
            output_file.write_text(
                f"Developer API fallback notice: {exc}\n\n{(result.text or '').strip()}",
                encoding="utf-8",
            )
            return output_file

    def generate_video(self, prompt: str, aspect_ratio: str = "16:9") -> Path:
        output_file = OUTPUTS_DIR / "generated_video_operation.json"
        try:
            operation = self.client.models.generate_videos(
                model=DEFAULT_VIDEO_MODEL,
                prompt=prompt,
                config=types.GenerateVideosConfig(
                    aspect_ratio=aspect_ratio,
                ),
            )
            output_file.write_text(
                json.dumps(
                    {
                        "operation_name": getattr(operation, "name", "video_job_started"),
                        "aspect_ratio": aspect_ratio,
                        "prompt": prompt,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception as exc:
            output_file.write_text(
                json.dumps(
                    {
                        "status": "fallback_brief",
                        "reason": str(exc),
                        "aspect_ratio": aspect_ratio,
                        "prompt": prompt,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return output_file

    def edit_media(
        self,
        media_type: str,
        file_path: Path,
        edit_instruction: str,
    ) -> Path:
        if media_type == "image":
            uploaded = self.client.files.upload(file=str(file_path))
            result = self.client.models.generate_content(
                model=DEFAULT_VISION_MODEL,
                contents=[uploaded, edit_instruction],
            )
            output_file = OUTPUTS_DIR / f"edited_{file_path.stem}.txt"
            output_file.write_text(result.text or "", encoding="utf-8")
            return output_file

        output_file = OUTPUTS_DIR / f"edited_{file_path.stem}_plan.txt"
        output_file.write_text(
            f"Requested video edit: {edit_instruction}",
            encoding="utf-8",
        )
        return output_file

    def caption_media(self, file_path: Path) -> Tuple[str, List[str]]:
        if file_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mov"}:
            uploaded = self.client.files.upload(file=str(file_path))
            prompt = (
                "Analyze this media and return strictly valid JSON with two keys: "
                "'description' (a detailed description) and 'tags' (a list of concise keyword strings)."
            )
            result = self.client.models.generate_content(
                model=DEFAULT_VISION_MODEL,
                contents=[uploaded, prompt],
            )
            raw_text = (result.text or "").strip()
            cleaned = (
                raw_text.removeprefix("```json")
                .removeprefix("```")
                .removesuffix("```")
                .strip()
            )
            try:
                data = json.loads(cleaned)
                description = str(data.get("description", raw_text))
                tags = [
                    str(t)
                    for t in data.get("tags", [])
                    if isinstance(t, (str, int, float))
                ]
                return description, tags
            except json.JSONDecodeError:
                return raw_text, []

        return (
            f"Stored output artifact at {file_path.name}",
            [file_path.suffix.lstrip(".") or "artifact"],
        )
