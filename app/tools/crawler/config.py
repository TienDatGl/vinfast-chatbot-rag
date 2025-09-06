from pathlib import Path

BASE_URL = "https://shop.vinfastauto.com/vn_vi/dat-coc-xe-dien-{}.html"
VF8_VF9_URL = "https://shop.vinfastauto.com/vn_vi/dat-coc-xe-{}.html"

DEFAULT_MODELS = ["vf3", "vf5", "vf6", "vf7", "vf8", "vf9"]

OUT_DIR = (Path(__file__).parent / "out").resolve()
DELAY_SECONDS = 0.5

# Generic selector for PDF anchors
PDF_SELECTOR = "a[href$='.pdf'], a[href*='.pdf']"

# OCR config
ENABLE_OCR = True        
OCR_PREFERRED = "ocrmypdf"  