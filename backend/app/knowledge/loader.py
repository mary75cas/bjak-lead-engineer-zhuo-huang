"""Load Markdown source files and their front matter."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_KEYS = ("source_type", "title", "as_of", "synthetic")


@dataclass(frozen=True)
class SourceDocument:
    path: Path
    meta: dict = field(default_factory=dict)
    body: str = ""

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def synthetic(self) -> bool:
        return str(self.meta.get("synthetic", "true")).lower() == "true"  # unknown => treat as synthetic


def parse_front_matter(text: str) -> tuple[dict, str]:
    """Minimal `key: value` front matter parser (no YAML dependency needed for flat keys)."""
    if not text.startswith("---"):
        return {}, text
    _, header, body = text.split("---", 2)
    meta = {}
    for line in header.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, body


def load_sources(data_dir: Path) -> list[SourceDocument]:
    docs = []
    for path in sorted(Path(data_dir).glob("*.md")):
        meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
        missing = [k for k in REQUIRED_KEYS if k not in meta]
        if missing:
            raise ValueError(f"{path.name}: front matter missing {missing}")
        docs.append(SourceDocument(path=path, meta=meta, body=body))
    if not docs:
        raise FileNotFoundError(f"No .md sources found in {data_dir}")
    return docs
