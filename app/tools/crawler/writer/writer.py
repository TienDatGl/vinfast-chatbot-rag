from __future__ import annotations
import os, json, hashlib, textwrap, re
from datetime import datetime
from pathlib import Path
import logging
from ..config import OUT_DIR
from ..schema import Manifest, ExtractedDoc
from app.config import settings
from pydantic import BaseModel


from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

def _read_text_safe(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def gather_sources_from_manifest(manifest: Manifest) -> dict:
    base_root = OUT_DIR.parent
    sources = []
    if manifest.saved_text:
        page_path = base_root / manifest.saved_text
        page_clean = Path(str(page_path).replace(".txt", ".clean.txt"))
        if page_clean.exists():
            sources.append({
                "id": "src_page",
                "type": "page",
                "file": str(page_clean),
                "text": _read_text_safe(page_clean),
            })
    for ptxt_rel in manifest.pdf_texts:
        ptxt = base_root / ptxt_rel
        ptxt_clean = Path(str(ptxt).replace(".txt", ".clean.txt"))
        use_path = ptxt_clean if ptxt_clean.exists() else ptxt
        sources.append({
                "id": f"src_pdf_{len(sources)}",
                "type": "pdf",
                "file": str(use_path),
                "text": _read_text_safe(use_path),
        })
    return {"model": manifest.model, "page_url": manifest.url, "sources": sources}

# === LLM (LangChain + Gemini) ===

def _get_llm():
    return ChatGoogleGenerativeAI(model=settings.default_llm_model, temperature=settings.temperature,  google_api_key=settings.GOOGLE_API_KEY)

EXTRACT_SCHEMA_DESC = textwrap.dedent("""
Bạn là trợ lý trích xuất dữ liệu xe điện. Chỉ trả về JSON theo **schema** sau (không thêm field khác):
{
  "model": string,
  "page_url": string|null,
  "crawl_date": string|null,             
  "tagline": string|null,
  "awards": string[]|null,
  "narrative": object|null,        

  "dimensions": {
    "length_mm": number|null,
    "width_mm": number|null,
    "height_mm": number|null,
    "wheelbase_mm": number|null,
    "ground_clearance_mm": number|null,
    "source_id": string|null
  }|null,

  "colors": {
    "exterior_basic": string[]|null,
    "exterior_premium": string[]|null,
    "interior": string[]|null,
    "source_id": string|null
  }|null,

  "trims": [
    {
      "name": string,                    
      "price_vnd": number|null,
      "currency": string|null,
      "performance": {
        "power_kw": number|null,
        "power_hp": number|null,
        "torque_nm": number|null,
        "drive_modes": ["ECO"|"NORMAL"|"SPORT"]|null,
        "drivetrain": "FWD"|"RWD"|"AWD"|null,
        "source_id": string|null
      }|null,
      "range_charging": {
        "cycle": "NEDC"|"WLTP"|"EPA"|null,
        "range_km": number|null,
        "battery_kwh": number|null,
        "ac_max_kw": number|null,
        "dc_max_kw": number|null,
        "fast_charge_min_10_70": number|null,
        "source_id": string|null
      }|null,
      "chassis": {
        "wheels_inch": number[]|null,
        "front_suspension": string|null,
        "rear_suspension": string|null,
        "brakes": string|null,
        "source_id": string|null
      }|null,
      "features": [ {"title": string, "desc": string, "source_id": string, "category": "exterior"|"interior"|"safety"|"adas"|"infotainment"|"comfort"|"connectivity"|"other"|null} ]|null,
      "specs": [ {"key": string, "value": number|string|null, "unit": string|null, "source_id": string} ]|null,
      "source_id": string|null
    }
  ]|null,

  "specs": [ {"key": string, "value": number|string|null, "unit": string|null, "source_id": string} ],
  "features": [ {"title": string, "desc": string, "source_id": string, "category": string|null} ],
  "faqs": [ {"q": string, "a": string, "source_id": string} ],

  "sources": [ {"id": string, "file": string|null, "spans": string|null} ]
}
Quy tắc:
- Không suy diễn; nếu không chắc -> để null.
- Mọi số liệu phải có `source_id` tương ứng trong mảng `sources`.
- Nếu nguồn mâu thuẫn, ưu tiên brochure/official; nếu vẫn không chắc -> để null.
""")
EXTRACT_SCHEMA_DESC_SAFE = EXTRACT_SCHEMA_DESC.replace("{", "{{").replace("}", "}}")

def extract_structured_json(model: str, page_url: str, collected: dict) -> dict | None:
    llm = _get_llm()
    if llm is None:
        return None

    # Chuẩn bị nguồn + prompt
    msgs, src_list = [], []
    for s in collected["sources"]:
        text = (s.get("text") or "").strip()
        if not text:
            continue
        src_id = s["id"]
        src_list.append({"id": src_id, "file": s["file"]})
        chunk = text[:4000]  # cắt bớt để tránh quá dài
        msgs.append(f"[SOURCE {src_id}]\nFILE: {s['file']}\n---\n{chunk}")

    parser = JsonOutputParser(pydantic_object=ExtractedDoc)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Bạn phải trả về JSON hợp lệ đúng schema. Không thêm mô tả ngoài JSON."),
        ("system", EXTRACT_SCHEMA_DESC_SAFE),
        ("user", "Model: {model}\nURL: {url}\n\nNguồn:\n{sources}\n\n"
                 "Hãy trả về JSON đúng schema ở trên.")
    ]).partial()

    chain = prompt | llm | parser

    try:
        result: ExtractedDoc = chain.invoke({
            "model": model,
            "url": page_url,
            "sources": "\n\n".join(msgs)
        })
        # LangChain parser may return a Pydantic model, dict, or JSON string depending on versions
        if isinstance(result, BaseModel):
            try:
                content_json = result.model_dump_json()
            except Exception:
                content_json = result.json()
            data = json.loads(content_json)
        elif isinstance(result, dict):
            data = result
        elif isinstance(result, str):
            data = json.loads(result)
        else:
            # Fallback: try to access .content or .text if provided
            payload = getattr(result, "content", None) or getattr(result, "text", None)
            if isinstance(payload, str):
                data = json.loads(payload)
            else:
                raise TypeError(f"Unexpected result type: {type(result)}")

        data["sources"] = src_list
        data["model"] = model
        return data
    except Exception as e:
        logging.getLogger("crawler").error("LLM extract (Gemini) failed: %s", e)
        return None

# === Renderers and chunkers ===

def render_markdown_from_json(data: dict, crawl_date: str, page_url: str) -> str:
    model = data.get("model") or ""
    tagline = data.get("tagline") or ""
    fm = [
        "---",
        f"model: {model}",
        f"url: {page_url}",
        f"crawl_date: {crawl_date}",
        "sources:",
    ]
    for s in data.get("sources", []):
        fm.append(f"  - id: {s.get('id')}")
        fm.append(f"    file: {s.get('file')}")
    fm.append("---\n")

    # Overview
    header = f"# {model} – Tổng quan\n\n" + (f"{tagline}\n\n" if tagline else "")

    # Dimensions
    dims = data.get("dimensions") or {}
    dims_rows = []
    if any(dims.get(k) for k in ["length_mm","width_mm","height_mm","wheelbase_mm","ground_clearance_mm"]):
        dims_rows.append("| Hạng mục | Thông số |")
        dims_rows.append("|---|---|")
        if dims.get("length_mm") and dims.get("width_mm") and dims.get("height_mm"):
            dims_rows.append(f"| Dài x Rộng x Cao | {dims['length_mm']} x {dims['width_mm']} x {dims['height_mm']} mm |")
        if dims.get("wheelbase_mm"):
            dims_rows.append(f"| Chiều dài cơ sở | {dims['wheelbase_mm']} mm |")
        if dims.get("ground_clearance_mm"):
            dims_rows.append(f"| Khoảng sáng gầm | {dims['ground_clearance_mm']} mm |")
    dims_md = ("## Kích thước\n" + "\n".join(dims_rows) + "\n\n") if dims_rows else ""

    # Specs (global)
    specs = data.get("specs") or []
    specs_rows = ["| Hạng mục | Thông số | Nguồn |", "|---|---|---|"] if specs else []
    for sp in specs:
        val = sp.get("value")
        unit = sp.get("unit")
        display = f"{val} {unit}".strip() if val is not None else "—"
        src = sp.get("source_id") or ""
        specs_rows.append(f"| {sp.get('key','')} | {display} | [^{src}] |")
    specs_md = ("## Thông số kỹ thuật (chung)\n" + "\n".join(specs_rows) + "\n\n") if specs_rows else ""

    # Trims
    trims = data.get("trims") or []
    trims_blocks = []
    for t in trims:
        lines = [f"### Bản {t.get('name','')}" ]
        if t.get("price_vnd"):
            lines.append(f"- Giá: {t['price_vnd']:,} VND")
        perf = t.get("performance") or {}
        if any(perf.get(k) for k in ["power_kw","power_hp","torque_nm","drivetrain","drive_modes"]):
            p = []
            if perf.get("power_kw"):
                p.append(f"Công suất: {perf['power_kw']} kW" + (f" / {perf['power_hp']} hp" if perf.get('power_hp') else ""))
            if perf.get("torque_nm"):
                p.append(f"Mô-men xoắn: {perf['torque_nm']} Nm")
            if perf.get("drivetrain"):
                p.append(f"Dẫn động: {perf['drivetrain']}")
            if perf.get("drive_modes"):
                p.append(f"Chế độ lái: {', '.join(perf['drive_modes'])}")
            lines.append("- Hiệu năng: " + "; ".join(p))
        rc = t.get("range_charging") or {}
        if any(rc.get(k) for k in ["cycle","range_km","battery_kwh","fast_charge_min_10_70","ac_max_kw","dc_max_kw"]):
            r = []
            if rc.get("range_km"):
                cyc = f" ({rc['cycle']})" if rc.get("cycle") else ""
                r.append(f"Phạm vi: {rc['range_km']} km{cyc}")
            if rc.get("battery_kwh"):
                r.append(f"Pin: {rc['battery_kwh']} kWh")
            if rc.get("fast_charge_min_10_70"):
                r.append(f"Sạc nhanh 10→70%: {rc['fast_charge_min_10_70']} phút")
            if rc.get("ac_max_kw") or rc.get("dc_max_kw"):
                acdc = []
                if rc.get("ac_max_kw"): acdc.append(f"AC {rc['ac_max_kw']} kW")
                if rc.get("dc_max_kw"): acdc.append(f"DC {rc['dc_max_kw']} kW")
                r.append("Công suất sạc: " + ", ".join(acdc))
            lines.append("- Pin & sạc: " + ", ".join(r))
        ch = t.get("chassis") or {}
        if any(ch.get(k) for k in ["wheels_inch","front_suspension","rear_suspension"]):
            c = []
            if ch.get("wheels_inch"): c.append(f"La-zăng: {', '.join(map(str, ch['wheels_inch']))} inch")
            if ch.get("front_suspension"): c.append(f"Treo trước: {ch['front_suspension']}")
            if ch.get("rear_suspension"): c.append(f"Treo sau: {ch['rear_suspension']}")
            lines.append("- Khung gầm: " + "; ".join(c))
        feats = t.get("features") or []
        if feats:
            lines.append("- Tính năng nổi bật:")
            for f in feats[:10]:
                lines.append(f"  - {f.get('title','')}: {f.get('desc','')} [^{f.get('source_id','')}]")
        trims_blocks.append("\n".join(lines))
    trims_md = ("## Phiên bản (Trims)\n" + "\n\n".join(trims_blocks) + "\n\n") if trims_blocks else ""

    # Colors
    colors = data.get("colors") or {}
    color_lines = []
    if colors.get("exterior_basic"): color_lines.append("- Màu ngoại thất (cơ bản): " + ", ".join(colors["exterior_basic"]))
    if colors.get("exterior_premium"): color_lines.append("- Màu ngoại thất (nâng cao): " + ", ".join(colors["exterior_premium"]))
    if colors.get("interior"): color_lines.append("- Màu nội thất: " + ", ".join(colors["interior"]))
    colors_md = ("## Tuỳ chọn màu sắc\n" + "\n".join(color_lines) + "\n\n") if color_lines else ""

    # Features (global)
    feats = data.get("features") or []
    feat_lines = [f"- **{f.get('title','')}**: {f.get('desc','')} [^{f.get('source_id','')}]" for f in feats]
    feats_md = ("## Tính năng (chung)\n" + ("\n".join(feat_lines) or "(Đang cập nhật)") + "\n\n")

    # Warranty & FAQs
    w = data.get("warranty") or {}
    w_line = []
    if w.get("years") is not None: w_line.append(f"Bảo hành: {w['years']} năm")
    if w.get("kms") is not None: w_line.append(f"{w['kms']} km")
    w_src = w.get("source_id") or ""
    w_md = "## Bảo hành & Dịch vụ\n" + ("; ".join(w_line) + (f" [^{w_src}]" if w_src else "") if w_line else "(Đang cập nhật)") + "\n\n"

    faqs = data.get("faqs") or []
    faq_lines = [f"**Q:** {it.get('q','')}\n\n**A:** {it.get('a','')} [^{it.get('source_id','')}]\n" for it in faqs]
    faq_md = "## Câu hỏi thường gặp\n" + ("\n".join(faq_lines) or "(Đang cập nhật)") + "\n\n"

    # Footnotes
    foots = [f"[^{s['id']}]: {s.get('file','')}" for s in data.get("sources", [])]

    md = "\n".join(fm) + header + dims_md + specs_md + trims_md + colors_md + feats_md + w_md + faq_md + "## Nguồn & Tham chiếu\n" + "\n".join(foots) + "\n"
    return md

def _hash_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:16]

def chunk_markdown(md: str, model: str, page_url: str, crawl_date: str) -> list[dict]:
    parts = re.split(r"\n(?=##?\s)", md)
    chunks, overlap, buf = [], 120, ""
    for part in parts:
        if len(buf) + len(part) < 1200:
            buf += ("\n" if buf else "") + part
            continue
        if buf:
            tid = _hash_id(buf)
            chunks.append({
                "id": f"{model}-article-{tid}",
                "model": model,
                "doc_type": "article",
                "section": "auto",
                "url": page_url,
                "crawl_date": crawl_date,
                "text": buf,
            })
            buf = buf[-overlap:] + "\n" + part
    if buf:
        tid = _hash_id(buf)
        chunks.append({
            "id": f"{model}-article-{tid}",
            "model": model,
            "doc_type": "article",
            "section": "auto",
            "url": page_url,
            "crawl_date": crawl_date,
            "text": buf,
        })
    return chunks

def specs_rows_from_json(data: dict, model: str, page_url: str, crawl_date: str) -> list[dict]:
    rows = []

    def _add_row(key: str, value, unit: str|None, source_id: str|None, section: str):
        display = f"{key}: {value} {unit or ''}".strip()
        rid = _hash_id(f"{model}|{display}|{source_id or ''}")
        rows.append({
            "id": f"{model}-spec-{rid}",
            "model": model,
            "doc_type": "spec",
            "section": section,
            "url": page_url,
            "crawl_date": crawl_date,
            "spec_key": key,
            "spec_value": value,
            "unit": unit,
            "source_id": source_id,
            "text": display,
        })

    # Global specs
    for sp in data.get("specs", []) or []:
        _add_row(sp.get("key",""), sp.get("value"), sp.get("unit"), sp.get("source_id"), "specs")

    # By trims
    for t in data.get("trims") or []:
        tname = t.get("name") or ""
        prefix = lambda k: f"{tname}.{k}" if tname else k
        if t.get("price_vnd"):
            _add_row(prefix("price_vnd"), t["price_vnd"], "VND", t.get("source_id"), "trim")
        perf = t.get("performance") or {}
        if perf.get("power_kw"):
            _add_row(prefix("power_kw"), perf["power_kw"], "kW", perf.get("source_id"), "performance")
        if perf.get("power_hp"):
            _add_row(prefix("power_hp"), perf["power_hp"], "hp", perf.get("source_id"), "performance")
        if perf.get("torque_nm"):
            _add_row(prefix("torque_nm"), perf["torque_nm"], "Nm", perf.get("source_id"), "performance")
        if perf.get("drivetrain"):
            _add_row(prefix("drivetrain"), perf["drivetrain"], None, perf.get("source_id"), "performance")
        if perf.get("drive_modes"):
            _add_row(prefix("drive_modes"), ", ".join(perf["drive_modes"]), None, perf.get("source_id"), "performance")
        rc = t.get("range_charging") or {}
        if rc.get("range_km"):
            cyc = f" ({rc['cycle']})" if rc.get("cycle") else ""
            _add_row(prefix(f"range_km{cyc}"), rc["range_km"], "km", rc.get("source_id"), "range_charging")
        if rc.get("battery_kwh"):
            _add_row(prefix("battery_kwh"), rc["battery_kwh"], "kWh", rc.get("source_id"), "range_charging")
        if rc.get("fast_charge_min_10_70"):
            _add_row(prefix("fast_charge_min_10_70"), rc["fast_charge_min_10_70"], "min", rc.get("source_id"), "range_charging")
        if rc.get("ac_max_kw"):
            _add_row(prefix("ac_max_kw"), rc["ac_max_kw"], "kW", rc.get("source_id"), "range_charging")
        if rc.get("dc_max_kw"):
            _add_row(prefix("dc_max_kw"), rc["dc_max_kw"], "kW", rc.get("source_id"), "range_charging")
        ch = t.get("chassis") or {}
        if ch.get("wheels_inch"):
            _add_row(prefix("wheels_inch"), ", ".join(map(str, ch["wheels_inch"])), "inch", ch.get("source_id"), "chassis")
        if ch.get("front_suspension"):
            _add_row(prefix("front_suspension"), ch["front_suspension"], None, ch.get("source_id"), "chassis")
        if ch.get("rear_suspension"):
            _add_row(prefix("rear_suspension"), ch["rear_suspension"], None, ch.get("source_id"), "chassis")

    return rows

# === Orchestrator ===

def run_writer_pipeline(manifest: Manifest) -> None:
    logger = logging.getLogger("crawler")
    collected = gather_sources_from_manifest(manifest)
    if not collected.get("sources"):
        logger.info("No sources to post-process for %s", manifest.model)
        return
    model = manifest.model
    page_url = manifest.url
    crawl_date = datetime.utcnow().strftime("%Y-%m-%d")

    data = extract_structured_json(model, page_url, collected)
    if data is None:
        logger.warning("Skip writer: GOOGLE_API_KEY not set hoặc LLM unavailable")
        return

    md = render_markdown_from_json(data, crawl_date, page_url)
    model_dir = OUT_DIR / model
    article_path = model_dir / f"{model}-article.md"
    article_path.write_text(md, encoding="utf-8")
    logger.info("Wrote article -> %s", article_path)

    chunks = chunk_markdown(md, model, page_url, crawl_date)
    specs_rows = specs_rows_from_json(data, model, page_url, crawl_date)

    chunks_path = model_dir / f"{model}-chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    specs_path = model_dir / f"{model}-specs.jsonl"
    with specs_path.open("w", encoding="utf-8") as f:
        for r in specs_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("Wrote chunks -> %s; specs -> %s", chunks_path, specs_path)