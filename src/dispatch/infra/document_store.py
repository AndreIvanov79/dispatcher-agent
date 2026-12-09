"""Where a load's files live: load sheets, tenders as received, later rate cons and PODs.

Local directory for now (`DISPATCH_DOCUMENTS_DIR`, default data/documents), laid out
as <tenant>/<load_id>/<file>. Google Drive or S3 can replace it behind the same two
methods. Content-addressed names never overwrite: a re-rendered sheet is a new file.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

from dispatch.domain import DocumentRef

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(name: str) -> str:
    cleaned = _UNSAFE.sub("_", Path(name).name).strip("._")
    return cleaned[:120] or "file"


class LocalDocumentStore:
    def __init__(self, root: str | Path = "data/documents") -> None:
        self.root = Path(root)

    async def put(
        self, tenant_id: str, load_id: str, *, kind: str, filename: str, mime_type: str,
        content: bytes,
    ) -> DocumentRef:  # fmt: skip
        digest = hashlib.sha256(content).hexdigest()
        stem, dot, ext = safe_name(filename).rpartition(".")
        name = f"{stem}-{digest[:8]}.{ext}" if dot else f"{ext}-{digest[:8]}"
        location = f"{safe_name(tenant_id)}/{safe_name(load_id)}/{name}"
        path = self.root / location
        if not path.exists():
            await asyncio.to_thread(self._write, path, content)
        return DocumentRef(
            kind=kind,
            filename=filename,
            mime_type=mime_type,
            location=location,
            sha256=digest,
            size=len(content),
        )

    async def get(self, ref: DocumentRef) -> bytes:
        path = (self.root / ref.location).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError(f"document location outside the store: {ref.location}")
        return await asyncio.to_thread(path.read_bytes)

    @staticmethod
    def _write(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(content)
        tmp.replace(path)
