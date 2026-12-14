"""Lightweight ONNX + RapidOCR backend for GstEngine Desktop (no PyTorch/Transformers)."""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

import phone_capture

BASE_DIR = Path(__file__).resolve().parent.parent
for _cand in (
    Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None,
    Path(getattr(sys, "_MEIPASS", "")) if getattr(sys, "frozen", False) else None,
    BASE_DIR,
    Path(os.getcwd()),
):
    if _cand and (_cand / "desktop_models").is_dir():
        BASE_DIR = _cand
        break

MODEL_DIR = BASE_DIR / "desktop_models"
MODEL_PATH = MODEL_DIR / "model_desktop_int8.onnx"
LABEL2ID_PATH = MODEL_DIR / "label2id.json"
CONFIG_PATH = MODEL_DIR / "config.json"
VOCAB_PATH = BASE_DIR / "vocab.txt"

_session = None
_tokenizer = None
_id2label = None
_max_len = 512
_ocr = None

WINDOW_OVERLAP_TOKENS = 96


def _load_model():
    global _session, _tokenizer, _id2label, _max_len
    if _session is not None:
        return _session, _tokenizer, _id2label, _max_len

    import onnxruntime as ort
    from tokenizers import BertWordPieceTokenizer

    with open(LABEL2ID_PATH, "r", encoding="utf-8") as f:
        l2i = json.load(f)
    _id2label = {int(v): k for k, v in l2i.items()}

    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
            _max_len = int(cfg.get("max_position_embeddings", 512))

    _tokenizer = BertWordPieceTokenizer(str(VOCAB_PATH), lowercase=True)
    _tokenizer.no_padding()
    _tokenizer.no_truncation()

    _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session, _tokenizer, _id2label, _max_len


def _get_ocr():
    global _ocr
    if _ocr is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr = RapidOCR()
    return _ocr


def _encode_word(tok, word: str):
    ids = tok.encode(word, add_special_tokens=False).ids
    return ids if ids else [100]  # [UNK] = 100 in bert-base-uncased


def _predict_window(words, boxes, session, tok, id2label, max_len):
    ids, attn, tts, bbox = [101], [1], [0], [[0, 0, 0, 0]]  # [CLS] = 101
    word_token_counts = []

    for w, b in zip(words, boxes):
        w_ids = _encode_word(tok, w)
        word_token_counts.append(len(w_ids))
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        x0 = max(0, min(1000, x0))
        y0 = max(0, min(1000, y0))
        x1 = max(x0 + 1, min(1000, x1))
        y1 = max(y0 + 1, min(1000, y1))
        for tid in w_ids:
            if len(ids) >= max_len - 1:
                break
            ids.append(tid)
            attn.append(1)
            tts.append(0)
            bbox.append([x0, y0, x1, y1])
        if len(ids) >= max_len - 1:
            break

    ids.append(102)  # [SEP] = 102
    attn.append(1)
    tts.append(0)
    bbox.append([0, 0, 0, 0])

    n = len(ids)
    if n < max_len:
        pad = max_len - n
        ids.extend([0] * pad)
        attn.extend([0] * pad)
        tts.extend([0] * pad)
        bbox.extend([[0, 0, 0, 0]] * pad)

    feed = {
        "input_ids": np.array([ids], dtype=np.int64),
        "attention_mask": np.array([attn], dtype=np.int64),
        "token_type_ids": np.array([tts], dtype=np.int64),
        "bbox": np.array([bbox], dtype=np.int64),
    }
    input_names = {inp.name for inp in session.get_inputs()}
    feed = {k: v for k, v in feed.items() if k in input_names}

    logits = session.run(None, feed)[0][0]
    preds = np.argmax(logits, axis=-1).tolist()

    labels = []
    idx = 1
    avail = len(preds) - 1
    for nt in word_token_counts:
        if idx >= avail:
            labels.append("O")
            continue
        labels.append(id2label.get(int(preds[idx]), "O"))
        idx += nt
    return labels


def predict_labels(words, boxes):
    if not words:
        return []
    session, tok, id2label, max_len = _load_model()
    counts = [len(_encode_word(tok, w)) for w in words]
    avail = max_len - 2

    if sum(counts) <= avail:
        return _predict_window(words, boxes, session, tok, id2label, max_len)

    windows = []
    i = 0
    while i < len(words):
        used, j = 0, i
        while j < len(words) and used + counts[j] <= avail:
            used += counts[j]
            j += 1
        if j == i:
            j = i + 1
        windows.append((i, j))
        if j >= len(words):
            break
        ov, k = 0, j
        while k > i and ov < WINDOW_OVERLAP_TOKENS:
            k -= 1
            ov += counts[k]
        i = k if k > i else i + 1

    labels = ["O"] * len(words)
    for a, b in windows:
        wl = _predict_window(words[a:b], boxes[a:b], session, tok, id2label, max_len)
        for off, lbl in enumerate(wl):
            pos = a + off
            if lbl != "O" and labels[pos] == "O":
                labels[pos] = lbl
    return labels


def pdf_words(data: bytes):
    import fitz

    doc = fitz.open(stream=data, filetype="pdf")
    words, boxes = [], []
    if len(doc) > 0:
        page = doc[0]
        pw, ph = page.rect.width, page.rect.height
        raw = page.get_text("words")
        if raw:
            for w in raw:
                x0, y0, x1, y1, txt = w[0], w[1], w[2], w[3], w[4]
                words.append(txt)
                boxes.append([x0 / pw * 1000, y0 / ph * 1000, x1 / pw * 1000, y1 / ph * 1000])
        else:
            # Scanned PDF without text layer -> render first page and run OCR
            pix = page.get_pixmap(dpi=200)
            return ocr_image(pix.tobytes("png"))
    return words, boxes


def ocr_image(data: bytes):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    ocr = _get_ocr()
    result, _ = ocr(np.array(img))
    words, boxes = [], []
    if result:
        for item in result:
            bbox, text = item[0], str(item[1]).strip()
            if not text:
                continue
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            # Split multi-word OCR lines into word boxes proportionally
            parts = text.split()
            if len(parts) == 1:
                words.append(parts[0])
                boxes.append([x0 / w * 1000, y0 / h * 1000, x1 / w * 1000, y1 / h * 1000])
            else:
                total_chars = max(1, sum(len(p) for p in parts))
                cur_x = x0
                span_w = max(1.0, x1 - x0)
                for p in parts:
                    pw = span_w * (len(p) / total_chars)
                    words.append(p)
                    boxes.append([cur_x / w * 1000, y0 / h * 1000, (cur_x + pw) / w * 1000, y1 / h * 1000])
                    cur_x += pw
    return words, boxes


def _parse_date_yyyymmdd(raw: str) -> str:
    s = raw.strip()
    for fmt in ("%d-%b-%Y", "%d/%b/%Y", "%d %b %Y", "%d-%B-%Y", "%d %B %Y", "%d-%m-%Y", "%d/%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y%m%d")
        except ValueError:
            pass
    return ""


def _fallback_items_from_text(raw_text: str) -> list[dict]:
    """Extract structured line items when ONNX misses table rows."""
    items = []
    pat = re.compile(
        r"\b\d+\s+([A-Za-z0-9][^|\n]{3,70}?)\s+(\d{4,8})\s+(\d+(?:\.\d+)?)\s+"
        r"(?:PCS|NOS|SET|UNIT|KG|MTR|BOX|EA)\s+([0-9,]+\.\d{2})\s+(?:[0-9,]+\.\d{2}|-)\s+"
        r"([0-9,]+\.\d{2})\s+([0-9,]+\.\d{2})\s+([0-9,]+\.\d{2})\s+([0-9,]+\.\d{2})",
        re.IGNORECASE,
    )
    for m in pat.finditer(raw_text):
        desc = " ".join(m.group(1).split())
        hsn = m.group(2)
        qty = float(m.group(3))
        rate = float(m.group(4).replace(",", ""))
        taxable = float(m.group(5).replace(",", ""))
        cgst = float(m.group(6).replace(",", ""))
        sgst = float(m.group(7).replace(",", ""))
        gst_rate = round(((cgst + sgst) / taxable) * 100.0, 2) if taxable > 0 else 18.0
        items.append({
            "desc": desc,
            "hsn": hsn,
            "qty": qty,
            "rate": rate,
            "taxable": taxable,
            "gst_rate": gst_rate,
            "cgst_amt": cgst,
            "sgst_amt": sgst,
        })
    return items


def process(words, boxes, source="upload"):
    labels = predict_labels(words, boxes)
    record = {
        "image_id": source,
        "vendor": "pred",
        "doc_type": "upload",
        "invoice_number": "",
        "words": words,
        "boxes": boxes,
        "labels": labels,
    }
    from extract_to_tally import field_spans, span_text

    spans = field_spans(record)
    fields = []
    seen = set()
    for a, b, f in spans:
        txt = span_text(record, a, b)
        if not txt.strip():
            continue
        key = (f, a)
        if key in seen:
            continue
        seen.add(key)
        fields.append((f, txt))

    out = {"fields": fields, "source": source}
    try:
        from extract_to_tally import find_valid_gstin, record_to_invoice
        from tally_xml import build_import

        invoice = record_to_invoice(record)
        raw_text = " ".join(str(w) for w in words)

        # 1. Supplier GSTIN (Mod-36 valid first, then strict 15-char GSTIN regex)
        if not invoice.get("gstin_supplier"):
            g = find_valid_gstin(raw_text)
            if not g:
                gm = re.search(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b", raw_text.upper())
                g = gm.group(1) if gm else ""
            if g:
                invoice["gstin_supplier"] = g
                fields.append(("SELLER_GSTIN", g))

        # 2. Place of Supply
        pm = re.search(r"Place\s+of\s+Supply\s*[:\-]?\s*(\d{2})\b", raw_text, re.IGNORECASE)
        if pm:
            invoice["place_of_supply"] = pm.group(1)
        elif not invoice.get("place_of_supply") and invoice.get("gstin_supplier"):
            invoice["place_of_supply"] = invoice["gstin_supplier"][:2]

        # 3. Invoice Number (prefer explicit Invoice Number label over IFSC-like codes)
        im = re.search(
            r"Invoice\s*(?:No|Number|#)\.?\s*[:\-]?\s*([A-Z0-9][A-Z0-9\-/]{3,24})",
            raw_text,
            re.IGNORECASE,
        )
        if im:
            cand_inv = im.group(1).strip()
            if cand_inv.upper() not in {"DATE", "NUMBER"}:
                invoice["invoice_no"] = cand_inv
                fields.append(("INVOICE_NUMBER", cand_inv))

        # 4. Invoice Date (DD-MMM-YYYY, DD/MM/YYYY, etc.)
        dm = re.search(
            r"(?:Invoice\s*Date\s*[:\-]?\s*)?(\d{1,2}[-/\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[-/\s]\d{2,4}|\d{1,2}[-/]\d{1,2}[-/]\d{4})",
            raw_text,
            re.IGNORECASE,
        )
        if dm:
            parsed_dt = _parse_date_yyyymmdd(dm.group(1))
            if parsed_dt:
                invoice["date"] = parsed_dt
                fields.append(("INVOICE_DATE", parsed_dt))

        # 5. Tax amounts (handles "CGST 9%): INR 75,354.75" and "CGST @ 9% 75,354.75")
        if float(invoice.get("cgst_total") or 0) == 0 and float(invoice.get("sgst_total") or 0) == 0 and float(invoice.get("igst_total") or 0) == 0:
            for key, pat in (
                ("cgst_total", r"\bCGST\b[^\n]{0,30}?([0-9,]+\.\d{2})"),
                ("sgst_total", r"\bSGST\b[^\n]{0,30}?([0-9,]+\.\d{2})"),
                ("igst_total", r"\bIGST\b[^\n]{0,30}?([0-9,]+\.\d{2})"),
            ):
                matches = re.findall(pat, raw_text, re.IGNORECASE)
                if matches:
                    val = float(matches[-1].replace(",", ""))
                    if 0 < val < float(invoice.get("total") or 1e12):
                        invoice[key] = val
                        fields.append((key.replace("_total", "_amount").upper(), f"{val:,.2f}"))

        # 6. Line items fallback
        if not invoice.get("items"):
            fallback_items = _fallback_items_from_text(raw_text)
            if fallback_items:
                invoice["items"] = fallback_items

        tot_v = float(invoice.get("total") or 0)
        tax_sum = float(invoice.get("cgst_total") or 0) + float(invoice.get("sgst_total") or 0) + float(invoice.get("igst_total") or 0)
        if tot_v > tax_sum:
            invoice["taxable_total"] = round(tot_v - tax_sum, 2)
        else:
            invoice["taxable_total"] = round(sum(float(it.get("taxable") or 0) for it in invoice.get("items", [])), 2)

        out["invoice"] = invoice
        out["xml"] = build_import(invoice, voucher_type="Purchase")
    except Exception as e:
        out["xml_error"] = str(e)
    return out


app = FastAPI(title="GstEngine Desktop v2.0")
app.include_router(phone_capture.router)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
