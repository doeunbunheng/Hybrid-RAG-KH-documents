"""Render PDF pages and save Khmer OCR with page numbers for review."""

import argparse
import json
from pathlib import Path

import pymupdf
from PIL import Image
from tesserocr import PSM, PyTessBaseAPI


ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = {"auto": PSM.AUTO, "column": PSM.SINGLE_COLUMN, "block": PSM.SINGLE_BLOCK}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--pages", type=int, nargs="+", required=True, help="One-based PDF pages.")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--layout", choices=LAYOUTS, default="auto")
    parser.add_argument("--model-dir", type=Path, default=ROOT / ".venv/khmer-ocr/best")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/ocr-review")
    args = parser.parse_args()

    if not (args.model_dir / "khm.traineddata").is_file():
        parser.error(f"Missing Khmer model at {args.model_dir / 'khm.traineddata'}")
    if not 100 <= args.dpi <= 600:
        parser.error("--dpi must be between 100 and 600")

    records = []
    with pymupdf.open(args.pdf) as document:
        if any(page < 1 or page > len(document) for page in args.pages):
            parser.error(f"Page numbers must be between 1 and {len(document)}")
        args.output.mkdir(parents=True, exist_ok=True)
        with PyTessBaseAPI(path=str(args.model_dir), lang="khm",
                           psm=LAYOUTS[args.layout]) as engine:
            for number in sorted(set(args.pages)):
                pixmap = document[number - 1].get_pixmap(dpi=args.dpi, colorspace=pymupdf.csRGB)
                image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                stem = f"{args.pdf.stem}-p{number:04d}"
                image.save(args.output / f"{stem}.png")
                engine.SetImage(image)
                engine.SetSourceResolution(args.dpi)
                text = engine.GetUTF8Text()
                confidence = engine.MeanTextConf()
                (args.output / f"{stem}.txt").write_text(text, encoding="utf-8")
                records.append({
                    "pdf_file": args.pdf.name, "pdf_page": number, "dpi": args.dpi,
                    "layout": args.layout, "confidence": confidence,
                    "review_status": "unreviewed", "text": text,
                })
                print(f"PDF page {number}: confidence {confidence}, {len(text)} characters", flush=True)

    report = args.output / f"{args.pdf.stem}-pages.jsonl"
    report.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n"
                              for record in records), encoding="utf-8")
    print(f"Saved page images, text, and {report}")


if __name__ == "__main__":
    main()
