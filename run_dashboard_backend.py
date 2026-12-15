"""Launch script for the unified Module 8 FastAPI backend."""

from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run("src.dashboard_backend.app:app", host="127.0.0.1", port=8000, reload=False)
