from datetime import datetime

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    gemini_configured: bool  # the model is ready to call (named before Ollama support)
    llm_provider: str
    gemini_model: str
    embedding_model: str
    timestamp: datetime
