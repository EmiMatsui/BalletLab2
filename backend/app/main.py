from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app import __version__
from app.api import health


def create_app() -> FastAPI:
    app = FastAPI(title="Ballet Lab 2.0", version=__version__)
    # Rejects DNS-rebinding requests. CORS is intentionally not enabled: the
    # frontend reaches the API same-origin through the Vite proxy.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.include_router(health.router, prefix="/api/v1")
    return app


app = create_app()
