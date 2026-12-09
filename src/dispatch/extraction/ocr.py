"""Local OCR for models that read only text.

    ocr:
      engine: rapidocr      # default: PaddleOCR models on ONNX (uv sync --extra ocr)
      engine: tesseract     # the system's tesseract (apt install tesseract-ocr;
                            #   uv sync --extra tesseract), languages: [eng]
      engine: off

OCR loses most of the layout: text comes back line by line. RapidOCR's boxes are put
back into rows, with ` | ` between boxes on the same row (it returns a line of prose as
one box, so separate boxes are table cells): a table row stays one line of cells. A
model that reads images directly does better on tables; OCR is the fallback for
text-only models. Both engines run locally: no per-page cost, and the document does
not leave the machine for this step.
"""

from __future__ import annotations

import hashlib
import io
import logging
import threading
from typing import Any, Protocol

from dispatch.config import OcrSettings

log = logging.getLogger(__name__)


class OcrEngine(Protocol):
    name: str

    def read(self, image: bytes) -> str: ...


class _Cached:
    """Intake and extraction may read the same image: recognize it once."""

    name = "base"

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()

    def read(self, image: bytes) -> str:
        key = hashlib.sha256(image).hexdigest()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        text = self._recognize(image)
        with self._lock:
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = text
        return text

    def _recognize(self, image: bytes) -> str:
        raise NotImplementedError


def rows(boxes: Any, texts: Any) -> str:
    """OCR boxes (4 corner points each) back into lines of text, left to right."""
    items = []
    for box, text in zip(boxes, texts, strict=True):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        items.append((min(xs), max(xs), min(ys), max(ys), str(text)))
    items.sort(key=lambda it: (it[2] + it[3]) / 2)
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for item in items:
        middle = (item[2] + item[3]) / 2
        if lines:
            top = min(i[2] for i in lines[-1])
            bottom = max(i[3] for i in lines[-1])
            if top <= middle <= bottom:
                lines[-1].append(item)
                continue
        lines.append([item])
    return "\n".join(
        " | ".join(it[4] for it in sorted(line, key=lambda it: it[0])) for line in lines
    )


class RapidOcrEngine(_Cached):
    name = "rapidocr"

    def __init__(self) -> None:
        super().__init__()
        from rapidocr import RapidOCR

        self._engine = RapidOCR(params={"Global.log_level": "warning"})  # no INFO chatter

    def _recognize(self, image: bytes) -> str:
        result: Any = self._engine(image)  # RapidOCROutput: boxes and texts
        if result.boxes is None or not result.txts:
            return ""
        return rows(result.boxes, result.txts)


class TesseractEngine(_Cached):
    name = "tesseract"

    def __init__(self, languages: list[str]) -> None:
        super().__init__()
        import pytesseract

        self._tesseract = pytesseract
        self._languages = "+".join(languages) or "eng"
        pytesseract.get_tesseract_version()  # fails here if the binary is missing

    def _recognize(self, image: bytes) -> str:
        from PIL import Image

        with Image.open(io.BytesIO(image)) as opened:
            text = self._tesseract.image_to_string(opened, lang=self._languages, config="--psm 4")
        return "\n".join(line.rstrip() for line in str(text).splitlines() if line.strip())


_engines: dict[tuple[str, tuple[str, ...]], OcrEngine | None] = {}
_engines_lock = threading.Lock()


def ocr_engine(settings: OcrSettings) -> OcrEngine | None:
    """The configured engine, or None (off, or not installed: logged once)."""
    if settings.engine == "off":
        return None
    key = (settings.engine, tuple(settings.languages))
    with _engines_lock:
        if key not in _engines:
            _engines[key] = _make(settings)
        return _engines[key]


def _make(settings: OcrSettings) -> OcrEngine | None:
    try:
        if settings.engine == "rapidocr":
            return RapidOcrEngine()
        return TesseractEngine(settings.languages)
    except ImportError:
        extra = "ocr" if settings.engine == "rapidocr" else "tesseract"
        log.warning("OCR engine %s is not installed (uv sync --extra %s): images are not read",
                    settings.engine, extra)  # fmt: skip
    except Exception as exc:  # e.g. pytesseract without the tesseract binary
        log.warning("OCR engine %s is unavailable (%s): images are not read", settings.engine, exc)
    return None
