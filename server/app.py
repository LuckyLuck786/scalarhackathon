"""
OpenEnv-compliant HTTP server wrapper.
Entry point for multi-mode deployment.
"""
import sys
import os
from pathlib import Path

# Add parent directory to sys.path to import parent modules
parent_dir = str(Path(__file__).parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Now import the FastAPI app from parent
from app import app
import uvicorn


def main():
    """
    Main entry point for OpenEnv deployment.
    Starts the FastAPI server with proper configuration.
    """
    port = int(os.environ.get("PORT", 7860))
    host = os.environ.get("HOST", "0.0.0.0")

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )


if __name__ == "__main__":
    main()
