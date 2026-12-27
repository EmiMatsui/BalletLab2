"""Run the development server: `python -m app` from the backend directory."""

import uvicorn

from app.config import BIND_HOST, REPO_ROOT, Settings

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=BIND_HOST,
        port=Settings().backend_port,
        reload=True,
        reload_dirs=[str(REPO_ROOT / "backend" / "app")],
    )
