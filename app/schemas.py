from pydantic import BaseModel, Field
from typing import Literal, Optional, List

class MediaGenerationRequest(BaseModel):
    media_type: Literal["image", "video"] = Field(..., description="Type of media to generate")
    prompt: str = Field(..., description="Detailed description of the scene to generate")
    aspect_ratio: str = Field("16:9", description="Output aspect ratio (e.g., 1:1, 16:9, 3:4)")
    duration_seconds: Optional[int] = Field(5, description="Video duration in seconds (for video only)")

class MediaEditRequest(BaseModel):
    media_type: Literal["image", "video"] = Field(...)
    prompt: str = Field(..., description="Requested edits on the file")
    edit_instruction: str = Field(..., description="Description of the requested change")

class MediaResponse(BaseModel):
    status: Literal["success", "failed"]
    media_type: Literal["image", "video"]
    operation: str
    output_path: str
    description: str = Field(..., description="Detailed and comprehensive generated description of the output")
    tags: List[str] = Field(default_factory=list, description="Extracted tags and semantic labels")
