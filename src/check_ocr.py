"""Compare Khmer OCR and embedded PDF text against verified pilot headings."""

import json
import re
import unicodedata
from pathlib import Path

import pymupdf
from PIL import Image
from tesserocr import PSM, PyTessBaseAPI


ROOT = Path(__file__).resolve().parents[1]
PAGE = 12


def comparable(text):
    return re.sub(r"[\s\u200b\u200c\u200d\ufeff]", "", unicodedata.normalize("NFC", text))


def recognize(image, model_path, mode):
    with PyTessBaseAPI(path=str(model_path), lang="khm", psm=mode) as engine:
        engine.SetImage(image)
        engine.SetSourceResolution(300)
        return engine.GetUTF8Text()


def main():
    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(ROOT / "data/pdfs/education-strategic-plan.pdf") as document:
        page = document[PAGE - 1]
        embedded = page.get_text(sort=True)
        pixmap = page.get_pixmap(dpi=300)
        pixmap.save(output / "ocr-page-12.png")
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    model_path = ROOT / ".venv/khmer-ocr"
    recognized = recognize(image, model_path, PSM.AUTO)
    (output / "ocr-page-12.txt").write_text(recognized, encoding="utf-8")

    pilot = ROOT / "data/pilot/passages.jsonl"
    records = [json.loads(line) for line in pilot.read_text(encoding="utf-8").splitlines()]
    headings = [record["text"] for record in records]
    for name, text in (("Embedded PDF text", embedded), ("Khmer OCR", recognized)):
        positions = [comparable(text).find(comparable(heading)) for heading in headings]
        found = [position for position in positions if position >= 0]
        print(f"{name}: {len(found)}/{len(headings)} exact headings after whitespace normalization")
        if len(found) > 1:
            print(f"  Matched headings are in source order: {found == sorted(found)}")
        for heading, position in zip(headings, positions):
            print(f"  {'OK' if position >= 0 else 'MISS'} {heading}")

    best = model_path / "best"
    if (best / "khm.traineddata").is_file():
        width, height = image.size
        # This crop covers the reform 8 heading and nearby lines on PDF page 12.
        region = image.crop((round(width * .18), round(height * .29),
                             round(width * .90), round(height * .40)))
        targeted = recognize(region, best, PSM.SINGLE_BLOCK)
        (output / "ocr-page-12-reform-8.txt").write_text(targeted, encoding="utf-8")
        reform = next(record["text"] for record in records
                      if record["passage_id"].endswith("-reform-8"))
        exact = comparable(reform) in comparable(targeted)
        without_slashes = comparable(reform) in comparable(targeted.replace("/", ""))
        print(f"Targeted reform 8 OCR matches exactly: {exact}")
        print(f"Targeted reform 8 OCR matches after ignoring stray slashes: {without_slashes}")


if __name__ == "__main__":
    main()
