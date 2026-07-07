from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal

class InferenceParams(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: Literal["anima", "kiwimix", "hassaku"] = "anima"
    negative_prompt: str = ""
    steps: int = Field(30, ge=1, le=100)
    cfg: float = Field(4.5, ge=1.0, le=20.0) # Default CFG for Anima
    scheduler: Literal["Euler a", "DPM++ 2M Karras", "FlowMatchEuler"] = "FlowMatchEuler" # Default scheduler for Anima
    width: Optional[int] = Field(None, ge=512, le=2048)
    height: Optional[int] = Field(None, ge=512, le=2048)
    pag_scale: float = Field(3.0, ge=0.0, le=10.0)
    sag_scale: float = Field(0.75, ge=0.0, le=10.0)

    @field_validator("width", "height", mode="after")
    @classmethod
    def must_be_multiple_of_8(cls, v):
        if v is not None and v % 8 != 0:
            raise ValueError("Dimensions must be a multiple of 8")
        return v

class JobInput(InferenceParams):
    """Input for async job submission."""
    webhook_url: Optional[str] = None
    aspect_ratio: Optional[str] = None
    seed: Optional[int] = None
    
    # Override width/height to be optional since aspect_ratio can define them
    width: Optional[int] = Field(None, ge=512, le=2048)
    height: Optional[int] = Field(None, ge=512, le=2048)

    @field_validator("aspect_ratio", mode="after")
    @classmethod
    def validate_aspect_ratio(cls, v):
        allowed = ["1:1", "16:9", "9:16", "21:9", "9:21", "3:2", "2:3", "4:5", "5:4"]
        if v and v not in allowed:
            raise ValueError(f"Invalid aspect ratio. Must be one of {allowed}")
        return v

class JobStatus(BaseModel):
    """Enum-like status for jobs."""
    status: Literal["queued", "generating", "completed", "failed"]

class JobStatusData(JobStatus):
    """Response for job status polling."""
    job_id: str
    updated_at: float
    error: Optional[str] = None

class JobSubmitResponse(BaseModel):
    """Response for job submission."""
    job_id: str
    status: Literal["queued"] = "queued"
