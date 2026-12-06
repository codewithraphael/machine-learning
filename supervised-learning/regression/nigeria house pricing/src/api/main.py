from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app
from src.api.middleware import RequestContextMiddleware
from src.api.routes import router
from src.database.init_db import init_db
from src.services.health import service_health
from src.utils.config import get_settings
from src.utils.logging_config import configure_logging

settings = get_settings()
configure_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)
app.add_middleware(RequestContextMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
)
app.include_router(router, prefix=settings.api_v1_prefix)
app.mount("/metrics", make_asgi_app())

@app.get("/", tags=["system"])
def root():
    return {"service": settings.app_name, "docs": "/docs"}

@app.get("/health", tags=["system"])
def health():
    return service_health()
