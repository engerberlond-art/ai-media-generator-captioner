 # AI Multimodal Media Studio: Generation, Editing & Captioning Pipeline

An end-to-end Python **FastAPI** system that integrates generative and vision AI models to create, edit, and analyze images and videos with structured metadata and captions.

## Live Demo & Docs

- **Live Demo Web App:** [https://ai-media-generator-captioner.onrender.com/](https://ai-media-generator-captioner.onrender.com/)
- **API Docs (Swagger):** [https://ai-media-generator-captioner.onrender.com/docs](https://ai-media-generator-captioner.onrender.com/docs)

## Features

- **Text-to-Image Generation:** Create images with customizable aspect ratios and quality presets (`standard`, `hd`, `ultra`).
- **Text-to-Video Generation:** Generate short videos from text prompts with configurable duration and aspect ratios.
- **Media Editing:** Apply prompt-driven edits to uploaded images or videos and return updated outputs or editing plans.
- **Multimodal Captioning & Metadata:** Analyze generated or edited media and return structured descriptions and tags in JSON.
- **Keep-Alive Automation:** Includes a GitHub Actions workflow (`main.yml`) to ping `/health` periodically on Render free hosting.

## Setup & Run

```bash
git clone https://github.com/engerberlond-art/ai-media-generator-captioner.git
cd ai-media-generator-captioner
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```
​Start the development server:
 
## Notes, Limitations & Potential Errors
​API Quota, Rate Limits & Network Timeouts: External AI model requests or fallback image/video providers may occasionally fail, hit rate limits, or time out—especially on free hosting tiers or heavy prompts. When primary models are unavailable, the service attempts fallback paths where supported, or returns a clear error message.
​Video Generation Constraints: Cloud video models may have duration limits, model/account availability restrictions, or longer processing times. If cloud video generation is unavailable or times out, the app may fall back to frame-based MP4 assembly or a keyframe preview.
​Free Tier Cold Starts & Resource Limits: On free cloud instances (such as Render), memory limits, temporary storage resets, or request timeouts can cause occasional errors during large uploads or multi-frame video rendering.
