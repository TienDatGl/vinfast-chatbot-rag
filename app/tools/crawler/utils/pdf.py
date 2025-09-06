from pathlib import Path
from typing import Optional
import re, subprocess
from pypdf import PdfReader


from ..config import ENABLE_OCR, OCR_PREFERRED
from .text import normalize_pdf_text

def is_text_sparse(text: str) -> bool:
    t = (text or "").strip()
    if len(t) >= 400:
        letters = sum(ch.isalpha() for ch in t)
        return letters / max(len(t), 1) < 0.2
    return len(t) < 120

async def ocr_with_ocrmypdf(pdf_path: Path):
    try:
        ocr_out = pdf_path.with_suffix(".ocr.pdf")
        subprocess.run(["ocrmypdf","--force-ocr","--skip-text","--optimize","1", str(pdf_path), str(ocr_out)],
                       check=True, capture_output=True)
        return ocr_out if ocr_out.exists() else None
    except Exception:
        return None

async def pdf_to_text(pdf_path: Path):
    try:
        reader = PdfReader(str(pdf_path))
        parts = []
        for p in reader.pages:
            t = (p.extract_text() or "").strip()
            if t: parts.append(t)
        content = re.sub(r"\r?\n\s*\n+", "\n\n", "\n\n".join(parts).strip())
        content = normalize_pdf_text(content)

        if ENABLE_OCR and is_text_sparse(content):
            print("      • Low text density detected, trying OCR…")
            ocr_pdf = None
            if OCR_PREFERRED == "ocrmypdf":
                ocr_pdf = await ocr_with_ocrmypdf(pdf_path)
            if ocr_pdf and ocr_pdf.suffix.lower().endswith(".pdf"):
                try:
                    reader = PdfReader(str(ocr_pdf))
                    parts = []
                    for p in reader.pages:
                        t = (p.extract_text() or "").strip()
                        if t: parts.append(t)
                    content = normalize_pdf_text("\n\n".join(parts).strip())
                except Exception:
                    pass
            elif ocr_pdf and ocr_pdf.suffix.lower().endswith(".txt"):
                return ocr_pdf

        out_txt = Path(str(pdf_path) + ".txt")
        out_txt.write_text(content, encoding="utf-8")
        return out_txt
    except Exception as e:
        print(f"    ! PDF text extraction failed for {pdf_path.name}: {e}")
        return None