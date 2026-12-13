"""PyInstaller sidecar entrypoint for GstEngine Desktop (lightweight ONNX)."""
import os
import re
import sys
import threading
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
from fastapi.responses import JSONResponse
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


@backend_onnx.app.post("/api/shutdown")
def api_shutdown():
    """Stop the local backend server cleanly."""
    threading.Timer(0.2, lambda: os._exit(0)).start()
    return JSONResponse({"ok": True, "detail": "Backend shutting down"})


@backend_onnx.app.post("/api/xml/save")
async def api_xml_save(payload: dict):
    """Save Tally XML directly to the user's Downloads folder (reliable in WebView2)."""
    xml = payload.get("xml", "")
    if not xml:
        return JSONResponse({"ok": False, "error": "No XML provided"}, status_code=400)
    downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    out_path = downloads / "tally_voucher.xml"
    out_path.write_text(xml, encoding="utf-8")
    return JSONResponse({"ok": True, "path": str(out_path)})


def _build_from_invoice(payload: dict) -> str:
    from tally_xml import build_import

    inv = payload.get("invoice") or {}
    include_inv = bool(payload.get("include_inventory", False))
    company = str(payload.get("company", "")).strip()
    return build_import(inv, voucher_type="Purchase", company=company, include_inventory=include_inv)


@backend_onnx.app.post("/api/tally/build")
async def api_tally_build(payload: dict):
    """Rebuild Tally XML from edited invoice fields in the UI."""
    try:
        xml = _build_from_invoice(payload)
        return JSONResponse({"ok": True, "xml": xml})
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=400)


@backend_onnx.app.post("/api/tally/push")
async def api_tally_push(payload: dict):
    """Push XML (or edited invoice) to TallyPrime :9000 with parsed Tally status."""
    from tally_client import parse_result, post_xml

    host = os.environ.get("TALLY_HOST", "127.0.0.1")
    port = int(os.environ.get("TALLY_PORT", "9000"))
    xml = payload.get("xml", "")
    if payload.get("invoice"):
        try:
            xml = _build_from_invoice(payload)
        except Exception as e:
            return JSONResponse({"ok": False, "error": f"XML build error: {e}"}, status_code=400)

    override_date = re.sub(r"[^0-9]", "", str(payload.get("override_date", "")))

    if not xml:
        return JSONResponse({"ok": False, "error": "No XML provided"}, status_code=400)

    if len(override_date) == 8:
        xml = re.sub(r"<DATE>[^<]*</DATE>", f"<DATE>{override_date}</DATE>", xml)
        xml = re.sub(r"<EFFECTIVEDATE>[^<]*</EFFECTIVEDATE>", f"<EFFECTIVEDATE>{override_date}</EFFECTIVEDATE>", xml)
        xml = re.sub(r"<REFERENCEDATE>[^<]*</REFERENCEDATE>", f"<REFERENCEDATE>{override_date}</REFERENCEDATE>", xml)

    try:
        resp = post_xml(xml, host=host, port=port)
        res = parse_result(resp)
        if res["errors"]:
            return JSONResponse({"ok": False, "error": " | ".join(res["errors"])}, status_code=400)
        created = sum(int(x) for x in res["created"] if str(x).isdigit())
        altered = sum(int(x) for x in res["altered"] if str(x).isdigit())
        ignored = sum(int(x) for x in res["ignored"] if str(x).isdigit())
        return JSONResponse({
            "ok": True,
            "detail": f"Tally imported — Created: {created}, Altered: {altered}, Ignored: {ignored}",
            "xml": xml,
            "result": res,
        })
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"Tally unreachable at {host}:{port}: {e}"}, status_code=502)


def main():
    port = int(os.environ.get("GST_PORT", "8000"))
    uvicorn.run(backend_onnx.app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
