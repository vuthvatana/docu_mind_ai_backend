"""FastAPI application entry point.

Run from the backend folder with:
    uvicorn main:app --reload --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

import logging

from config import settings
from routes import admin, auth, chat, dashboard, documents, health, profile, settings as settings_routes, tools
from services import problems
from services.ingestion_service import recover_interrupted

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(name)s: %(message)s")
logging.getLogger().addHandler(problems.Handler())  # for the admin dashboard
if not settings.log_questions:
    # These log every address they open, and a web search has the question in its address.
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: make sure the storage folders exist, and clean up
    # documents that were mid-processing when the server last stopped.
    settings.ensure_directories()
    recover_interrupted()
    yield


app = FastAPI(
    title=f"{settings.app_name} API",
    version=settings.app_version,
    description="Retrieval-Augmented Generation backend for chatting with documents.",
    lifespan=lifespan,
)

# Allow the Vite dev server (and other configured origins) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],  # the name of a downloaded file
)

# All API routes live under /api
app.include_router(health.router, prefix="/api")
app.include_router(auth.router, prefix="/api")
app.include_router(admin.router, prefix="/api")
app.include_router(documents.router, prefix="/api")
app.include_router(dashboard.router, prefix="/api")
app.include_router(chat.router, prefix="/api")
app.include_router(tools.router, prefix="/api")
app.include_router(profile.router, prefix="/api")
app.include_router(settings_routes.router, prefix="/api")
