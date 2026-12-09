"""Images in an email, ready for a model that reads them or for OCR.

    screenshots and photos   attached or pasted into the body (signature logos skipped)
    scanned PDFs             PDFs without a text layer, rendered page by page

Every image is re-encoded as JPEG (EXIF rotation applied, transparency flattened)
and scaled down when huge, so the request size and the model's image tokens stay
bounded. At most MAX_IMAGES images and MAX_SCAN_PAGES pages per scan are taken.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass

from dispatch.ports.mail import Attachment, MailMessage

log = logging.getLogger(__name__)

MAX_IMAGES = 8
MAX_SCAN_PAGES = 4
MAX_SIDE = 3000  # px; models resize further themselves, this bounds the upload
MAX_PIXELS = 4_000_000
MIN_SIDE = 64  # smaller: icons and tracking pixels
INLINE_MIN_PIXELS = 300 * 300  # pasted screenshots yes, signature logos no
SCAN_SCALE = 2.0  # PDF points → pixels: about 144 dpi, enough for small print


@dataclass(frozen=True)
class ImagePart:
    filename: str  # the attachment it came from
    data: bytes  # JPEG
    width: int
    height: int
    page: int | None = None  # page number within a scanned PDF
    mime_type: str = "image/jpeg"

    @property
    def label(self) -> str:
        return f"{self.filename}, page {self.page}" if self.page else self.filename


def _encode(image: object) -> tuple[bytes, int, int]:
    from PIL import Image

    assert isinstance(image, Image.Image)
    image = image.convert("RGB")  # palette, alpha, CMYK, grayscale
    scale = min(1.0, MAX_SIDE / max(image.size), (MAX_PIXELS / (image.width * image.height)) ** 0.5)
    if scale < 1.0:
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=85)
    return buf.getvalue(), image.width, image.height


def normalize_image(content: bytes, *, min_pixels: int = 0) -> tuple[bytes, int, int] | None:
    """JPEG bytes and size, or None for what is not worth reading (or not an image)."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(content)) as opened:
            image = ImageOps.exif_transpose(opened)
            if min(image.size) < MIN_SIDE or image.width * image.height < min_pixels:
                return None
            return _encode(image)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        log.warning("cannot read image: %s", exc)
        return None


def _is_pdf(attachment: Attachment) -> bool:
    return (
        attachment.mime_type.lower() == "application/pdf"
        or attachment.filename.lower().endswith(".pdf")
    )


def _has_text_layer(content: bytes) -> bool:
    from dispatch.extraction.attachments import pdf_text

    try:
        return bool(pdf_text(content, max_pages=MAX_SCAN_PAGES))
    except Exception:
        return False


def pdf_pages(content: bytes, filename: str, *, max_pages: int = MAX_SCAN_PAGES) -> list[ImagePart]:
    """Render the first pages of a PDF (pypdfium2: no system libraries needed)."""
    import pypdfium2 as pdfium

    parts = []
    try:
        pdf = pdfium.PdfDocument(content)
    except pdfium.PdfiumError as exc:
        log.warning("cannot render %s: %s", filename, exc)
        return []
    try:
        for index in range(min(len(pdf), max_pages)):
            page = pdf[index]
            try:
                image = page.render(scale=SCAN_SCALE).to_pil()
            finally:
                page.close()
            data, width, height = _encode(image)
            parts.append(ImagePart(filename, data, width, height, page=index + 1))
    finally:
        pdf.close()
    return parts


def message_images(msg: MailMessage, *, max_images: int = MAX_IMAGES) -> list[ImagePart]:
    """The email's images worth reading: attached and pasted ones, and scanned pages."""
    parts: list[ImagePart] = []
    for attachment in msg.attachments:
        if len(parts) >= max_images:
            log.info("%s: more than %s images, the rest are not read", msg.message_id, max_images)
            break
        if attachment.mime_type.lower().startswith("image/"):
            min_pixels = INLINE_MIN_PIXELS if attachment.inline else 0
            if found := normalize_image(attachment.content, min_pixels=min_pixels):
                parts.append(ImagePart(attachment.filename, *found))
        elif _is_pdf(attachment) and not _has_text_layer(attachment.content):
            pages = pdf_pages(attachment.content, attachment.filename)
            parts.extend(pages[: max_images - len(parts)])
    return parts
