"""PyInstaller sidecar entrypoint for GstEngine Desktop."""
import os
import sys
from pathlib import Path


def _resolve_root() -> Path:
    if getattr(sys, "frozen", False):
        # PyInstaller onefile/onedir unpack dir or exe dir
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


ROOT = _resolve_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Ensure working directory has access to bundled models/resources
os.chdir(ROOT)

import uvicorn
from fastapi.middleware.cors import CORSMiddleware
import phone_demo
import phone_capture

phone_demo.app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@phone_demo.app.get("/api/info")
def api_info():
    port = int(os.environ.get("GST_PORT", "8000"))
    ip = phone_capture.lan_ip()
    return {
        "ok": True,
        "port": port,
        "lan_ip": ip,
        "capture_url": f"http://{ip}:{port}/capture",
    }


def main():
    port = int(os.environ.get("GST_PORT", "8000"))
    uvicorn.run(phone_demo.app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
