import argparse
import json
import sys
from pathlib import Path
# Ensure project root is importable when running as a script
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.tools.crawler.schema import Manifest
from app.tools.crawler.writer.writer import run_writer_pipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, help="Tên model cần chạy (vd: vf6). Bỏ trống để chạy tất cả.")
    args = parser.parse_args()

    # load manifest file
    MANIFEST_PATH = Path("app/tools/crawler/out/manifest.json")
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    manifests = [Manifest(**m) for m in data]
    if args.model:
        manifests = [m for m in manifests if m.model.lower() == args.model.lower()]

    for m in manifests:
        print(f"▶️ Running writer pipeline for model: {m.model}")
        run_writer_pipeline(m)

    print("done")

if __name__ == "__main__":
    main()