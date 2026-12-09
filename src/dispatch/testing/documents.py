"""Synthetic screenshots and scans of fixture text, for tests and image evals.

No real documents in the repository: an anonymized fixture email is drawn as a
picture (a "screenshot") or as an image-only PDF (a "scan", no text layer).

Fixture emails keep tables the way a plain-text export flattens them: a row of
starred header cells, then a row of starred values (`*Shipment ID* *Equipment*`
over `*30100001* *DRY*`). A mail client shows a grid, so that is what is drawn:
the picture has the layout a real screenshot has, and losing it is OCR's problem.
"""

from __future__ import annotations

import io
import re
import textwrap
from typing import Any

STARRED_ROW = re.compile(r"^\s*(\*[^*]+\*\s*)+$")
CELL = re.compile(r"\*([^*]+)\*")
MARGIN, PAD = 20, 8

type Block = str | tuple[list[str], list[str]]  # a line of text, or (headers, values)


def blocks(text: str) -> list[Block]:
    """Lines of text and two-row tables (header cells over value cells)."""
    lines: list[str] = []
    for line in text.splitlines():
        if lines and lines[-1].count("*") % 2:  # a starred cell wrapped onto this line
            lines[-1] += " " + line.strip()
        else:
            lines.append(line)
    out: list[Block] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines) and STARRED_ROW.match(lines[i]) and STARRED_ROW.match(lines[i + 1]):
            head, values = CELL.findall(lines[i]), CELL.findall(lines[i + 1])
            if len(head) == len(values) > 1:
                out.append(([c.strip() for c in head], [c.strip() for c in values]))
                i += 2
                continue
        out.append(lines[i].replace("*", ""))  # bold markers: plain text in the picture
        i += 1
    return out


def text_image(text: str, *, columns: int = 90, size: int = 20) -> bytes:
    """PNG of the email, black on white, tables as grids: like a screenshot of it."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=size)
    left, top, right, bottom = font.getbbox("M" * columns)
    line_height = int((bottom - top) * 1.5)
    row_height = line_height + PAD

    layout: list[tuple[str, Any]] = []
    height, width = 2 * MARGIN, int(right - left)
    for block in blocks(text):
        if isinstance(block, str):
            for part in textwrap.wrap(block, columns) or [""]:
                layout.append(("text", part))
                height += line_height
        else:
            widths = [int(max(font.getlength(h), font.getlength(v))) + 2 * PAD
                      for h, v in zip(*block, strict=True)]  # fmt: skip
            layout.append(("table", (block, widths)))
            height += 2 * row_height + PAD
            width = max(width, sum(widths))

    image = Image.new("RGB", (width + 2 * MARGIN, height), "white")
    draw = ImageDraw.Draw(image)
    y = MARGIN
    for kind, item in layout:
        if kind == "text":
            draw.text((MARGIN, y), item, fill="black", font=font)
            y += line_height
            continue
        (head, values), widths = item
        for row, cells in enumerate((head, values)):
            x = MARGIN
            for cell, cell_width in zip(cells, widths, strict=True):
                box = (x, y, x + cell_width, y + row_height)
                draw.rectangle(box, fill="#e6e6e6" if row == 0 else "white", outline="#999999")
                draw.text((x + PAD, y + PAD // 2), cell, fill="black", font=font)
                x += cell_width
            y += row_height
        y += PAD
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return buf.getvalue()


def scanned_pdf(text: str) -> bytes:
    """A PDF whose only content is a picture of `text`: no text layer, like a scan."""
    from PIL import Image

    with Image.open(io.BytesIO(text_image(text))) as page:
        buf = io.BytesIO()
        page.convert("RGB").save(buf, "PDF", resolution=144)
    return buf.getvalue()
