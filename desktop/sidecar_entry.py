"""PyInstaller sidecar entrypoint for GstEngine Desktop (lightweight ONNX)."""
import os
import sys
from pathlib import Path


def _resolve_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


ROOT = _resolve_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DESKTOP_DIR = ROOT / "desktop"
if DESKTOP_DIR.is_dir() and str(DESKTOP_DIR) not in sys.path:
    sys.path.insert(0, str(DESKTOP_DIR))

os.chdir(ROOT)

import uvicorn
import backend_onnx
import phone_capture

# Register as 'phone_demo' so phone_capture.py imports work without PyTorch
sys.modules["phone_demo"] = backend_onnx


@backend_onnx.app.get("/api/info")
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
    uvicorn.run(backend_onnx.app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
