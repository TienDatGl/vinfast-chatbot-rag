import re
from typing import List
from playwright.async_api import TimeoutError as PWTimeout

def sanitize_filename(s: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", s, flags=re.UNICODE).strip("_") or "unnamed"

async def get_all_page_text(page) -> str:
    try:
        js = """
        () => {
          const root = document.body ? document.body.cloneNode(true) : null;
          if (!root) return '';
          const removeAll = (el, sel) => el.querySelectorAll(sel).forEach(n => n.remove());
          removeAll(root, 'header, header *');
          removeAll(root, '.content-asset, .content-asset *');
          removeAll(root, 'script, style, noscript, template');
          return root.innerText || '';
        }
        """
        txt = await page.evaluate(js)
    except PWTimeout:
        txt = await page.evaluate("document.body ? document.body.innerText : ''")
    # collapse blank lines
    import re as _re
    return _re.sub(r"\r?\n\s*\n+", "\n\n", (txt or '').strip())

async def find_pdf_links(page) -> List[str]:
    try:
        # 1) First-pass: only pick <a> that look like brochure PDFs by href or anchor text
        links = await page.eval_on_selector_all(
            "a",
            "els => Array.from(new Set(els\n  .map(e => ({ href: e.href, text: (e.textContent || '').toLowerCase() }))\n  .filter(o => o.href && o.href.toLowerCase().includes('.pdf') && (o.href.toLowerCase().includes('brochure') || o.text.includes('brochure')))\n  .map(o => o.href)\n))"
        )

        # 2) Second-pass: verify after redirects. Accept only if the final filename contains 'brochure'.
        from urllib.parse import urlparse, unquote
        import re as _re

        verified: List[str] = []
        for u in (links or []):
            try:
                # Follow redirects (some brochure links rename file at the final URL)
                resp = await page.request.get(u, timeout=15000)
                final_url = getattr(resp, 'url', u) or u
                cd = resp.headers.get('content-disposition', '') if hasattr(resp, 'headers') else ''

                # Parse filename from Content-Disposition if present
                filename = ''
                if cd:
                    m = _re.search(r"filename\*?=([^;]+)", cd, flags=_re.I)
                    if m:
                        filename = m.group(1).strip().strip('"').strip("'")

                # Fallback to basename of final URL path
                if not filename:
                    filename = unquote(urlparse(final_url).path.rsplit('/', 1)[-1])

                fname = (filename or '').lower()
                if fname.endswith('.pdf') and 'brochure' in fname:
                    verified.append(u)
            except Exception:
                # Ignore any failures for individual links
                continue

        # 3) De-dup while preserving order
        seen = set()
        result = [x for x in verified if not (x in seen or seen.add(x))]
        return result
    except Exception:
        return []