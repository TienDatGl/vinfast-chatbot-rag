import re, unicodedata

KEEP_REGEXES = [
    r"\b(vf\s*[3-9])\b",
    r"\b(giá|price|vnd|vnđ|usd)\b",
    r"\b(km|km/lần|km\/lần|km\/h)\b",
    r"\b(kwh|kw|mã lực|hp|nm)\b",
    r"\b(pin|battery|dung lượng)\b",
    r"\b(bảo hành|warranty|dịch vụ)\b",
    r"\b(màu|color|tuỳ chọn|phiên bản)\b",
    r"\b(kích thước|dài|rộng|cao|mm)\b",
    r"\b(sạc|charging|thời gian sạc)\b",
    r"\b(ADAS|an toàn|túi khí|phanh)\b",
]
DENY_REGEXES = [
    r"^\s*[×x]\s*$",
    r"\b(về đầu trang|back to top)\b",
    r"\b(đăng nhập|đăng ký|login|sign\s*in|sign\s*up)\b",
    r"\b(họ và tên|nhập số điện thoại|số điện thoại|điện thoại|mật khẩu|xác nhận mật khẩu|email)\b",
    r"\b(chính sách bảo mật|điều khoản|cookie|privacy|terms)\b",
    r"\b(hotline|tổng đài|liên hệ|bấm để gọi|gọi ngay|call now|contact\s*us|get in touch)\b",
    r"\b(zalo|facebook|fanpage|youtube|tiktok|instagram|ig|messenger)\b",
    # emails
    r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}",
    # urls
    r"https?://\S+|\bwww\.[^\s]+",
    # vietnam phone numbers starting with +84 or 0 (9-12 digits, allowing separators)
    r"\b(\+?84|0)([\s\.-]?\d){8,11}\b",
    # CTAs & forms
    r"\b(đăng ký tư vấn|liên hệ tư vấn|yêu cầu gọi lại|nhận tư vấn|đặt lịch|đặt hẹn|gửi thông tin)\b",
    # footer/legal/noise
    r"\b(kiểm tra email|đổi mật khẩu thành công)\b",
    r"\b(bản quyền|copyright)\b",
]

UNI_RE = re.compile(r"/uni([0-9A-Fa-f]{4,6})")
GLYPH_FIXES = {"/hyphen.case": "-", "/hyphen": "-", "/space": " ", "\u200b": "", "\u200c": "", "\u200d": ""}

def _norm_ws(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", s).strip()

def _looks_useful(line: str) -> bool:
    for rx in DENY_REGEXES:
        if re.search(rx, line, flags=re.IGNORECASE): return False
    if len(line) < 3 and not re.search(r"[0-9]", line): return False
    for rx in KEEP_REGEXES:
        if re.search(rx, line, flags=re.IGNORECASE): return True
    return bool(re.search(r"[A-Za-zÀ-ỹ]", line))

def clean_text(raw: str) -> str:
    if not raw: return ""
    lines = [_norm_ws(l) for l in re.split(r"\r?\n+", raw)]
    lines = [l for l in lines if l and _looks_useful(l)]
    seen, out = set(), []
    for l in lines:
        low = l.lower()
        if low in seen: continue
        if out and out[-1].lower() == low: continue
        seen.add(low); out.append(l)
    return "\n".join(out).strip()

def normalize_pdf_text(s: str) -> str:
    def repl(m):
        try: return chr(int(m.group(1), 16))
        except: return m.group(0)
    s = UNI_RE.sub(repl, s)
    for k, v in GLYPH_FIXES.items():
        s = s.replace(k, v)
    s = re.sub(r"\r\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()