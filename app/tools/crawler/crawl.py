import asyncio, os, json
from pathlib import Path
from typing import List, Optional
from dataclasses import asdict
from playwright.async_api import async_playwright, TimeoutError as PWTimeout

from .config import BASE_URL, VF8_VF9_URL, DEFAULT_MODELS, OUT_DIR, DELAY_SECONDS, PDF_SELECTOR
from .schema import Manifest
from .utils.html import get_all_page_text, find_pdf_links, sanitize_filename
from .utils.text import clean_text
from .utils.pdf import pdf_to_text
from .io import save_bytes

from .loging_setup import setup_logging
import logging

def parse_models_arg() -> List[str]:
    env_models = os.getenv("MODELS")
    if env_models:
        items = [m.strip().lower() for m in env_models.split(",") if m.strip()]
        return items or DEFAULT_MODELS
    import argparse
    parser = argparse.ArgumentParser(description="VinFast crawler (text + PDF)")
    parser.add_argument("--models", type=str, default="", help="Comma-separated, e.g. vf3,vf6,vf9")
    args = parser.parse_args()
    if args.models:
        items = [m.strip().lower() for m in args.models.split(",") if m.strip()]
        return items or DEFAULT_MODELS
    return DEFAULT_MODELS

async def crawl_model(play, model: str, base_url: str) -> Optional[Manifest]:
    url = base_url.format(model)
    logger = logging.getLogger("crawler")
    logger.info("Crawling %s -> %s", model.upper(), url)

    browser = await play.chromium.launch(headless=True)
    context = await browser.new_context(
        user_agent=("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125 Safari/537.36"),
        viewport={"width": 1280, "height": 800},
        java_script_enabled=True,
        accept_downloads=True,
    )
    page = await context.new_page()
    req = await play.request.new_context()

    model_dir = OUT_DIR / model
    model_dir.mkdir(parents=True, exist_ok=True)

    manifest = Manifest(model=model, url=url)

    try:
        await page.goto(url, wait_until="domcontentloaded", timeout=45_000)

        text_content = await get_all_page_text(page)
        cleaned_text = clean_text(text_content)
        text_path = model_dir / f"{model}-page.txt"
        text_path.write_text(text_content, encoding="utf-8")
        (model_dir / f"{model}-page.clean.txt").write_text(cleaned_text, encoding="utf-8")
        manifest.saved_text = str(text_path.relative_to(OUT_DIR.parent))

        pdf_urls = await find_pdf_links(page)
        if not pdf_urls:
            try:
                pdf_urls = await page.eval_on_selector_all(PDF_SELECTOR, "els => els.map(e => e.href)")
            except Exception:
                pdf_urls = []

        if pdf_urls:
            import re as _re
            from urllib.parse import urlparse, unquote

            BROCHURE_KEYS = ("brochure", "brochures")
            for idx, pdf_url in enumerate(pdf_urls, start=1):
                try:
                    res = await req.get(pdf_url, timeout=60_000)
                    if not res.ok:
                        logger.error("Failed PDF %s: %s", res.status, pdf_url)
                        continue

                    # Determine final filename after redirects
                    final_url = getattr(res, "url", pdf_url) or pdf_url
                    cd = res.headers.get("content-disposition", "") if hasattr(res, "headers") else ""

                    filename = ""
                    if cd:
                        m = _re.search(r"filename\*?=([^;]+)", cd, flags=_re.I)
                        if m:
                            filename = m.group(1).strip().strip('"').strip("'")
                    if not filename:
                        filename = unquote(urlparse(final_url).path.rsplit('/', 1)[-1])

                    fname_lower = (filename or '').lower()
                    # Only accept PDFs whose final filename contains brochure keywords
                    if not (fname_lower.endswith('.pdf') and any(k in fname_lower for k in BROCHURE_KEYS)):
                        logger.warning("Skip non-brochure PDF: %s", filename or final_url)
                        continue

                    # Ensure single .pdf extension and build a safe output name
                    base = filename or 'brochure.pdf'
                    if not base.lower().endswith('.pdf'):
                        base = f"{base}.pdf"
                    safe = sanitize_filename(f"{model}-{idx}-{base}")
                    out_pdf = model_dir / safe

                    data = await res.body()
                    save_bytes(out_pdf, data)
                    manifest.pdfs.append(str(out_pdf.relative_to(OUT_DIR.parent)))
                    logger.info("Downloaded PDF -> %s", out_pdf)
                    txt_path = await pdf_to_text(out_pdf)
                    if txt_path:
                        manifest.pdf_texts.append(str(txt_path.relative_to(OUT_DIR.parent)))
                        logger.debug("Extracted text -> %s", txt_path)
                        # also write cleaned version
                        try:
                            raw = Path(txt_path).read_text(encoding="utf-8", errors="ignore")
                            (Path(str(txt_path).replace('.txt', '.clean.txt'))).write_text(
                                clean_text(raw), encoding="utf-8"
                            )
                        except Exception as _e:
                            logger.error("Failed to clean PDF text: %s", _e)
                        if str(txt_path).endswith(".ocr.txt") or (out_pdf.with_suffix(".ocr.pdf").exists()):
                            manifest.pdf_ocr.append(str(out_pdf.relative_to(OUT_DIR.parent)))
                            logger.debug("(OCR applied)")
                except Exception as e:
                    logger.error("Error downloading PDF: %s :: %s", pdf_url, e, exc_info=True)
        else:
            logger.info("No PDF links found on page.")

        manifest.ok = True

    except PWTimeout:
        err = f"Timeout loading {url}"
        logger.error("%s", err)
        manifest.error = err
    except Exception as e:
        err = f"Error on {model}: {e}"
        logger.error("%s", err, exc_info=True)
        manifest.error = str(e)
    finally:
        await req.dispose()
        await context.close()
        await browser.close()

    return manifest

async def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clear existing data in OUT_DIR before saving new results
    for item in OUT_DIR.iterdir():
        if item.is_dir():
            import shutil
            shutil.rmtree(item)
        else:
            item.unlink()
    setup_logging()
    logger = logging.getLogger("crawler")
    models = parse_models_arg()
    logger.info("Output dir: %s", OUT_DIR)
    logger.info("Models: %s", ", ".join(models))

    manifests = []
    async with async_playwright() as play:
        for model in models:
            base = VF8_VF9_URL if model in ("vf8", "vf9") else BASE_URL
            m = await crawl_model(play, model, base)
            if m: manifests.append(m)
            await asyncio.sleep(DELAY_SECONDS)

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps([asdict(m) for m in manifests], ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    logger.info("Wrote manifest -> %s", manifest_path)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())