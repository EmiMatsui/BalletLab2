from fastapi import APIRouter

from app import __version__
from app.schemas.health import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health")
def get_health() -> HealthResponse:
    """Report that the API process is up. Does not probe models or storage."""
    return HealthResponse(status="ok", service="balletlab-backend", version=__version__)
