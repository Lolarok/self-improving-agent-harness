"""File-backed storage for reusable workflow methods."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class MethodLibrary:
    """Stores human-readable reusable methods as JSON files."""

    def __init__(self, directory: str | Path = "data/methods") -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _slug(name: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        if not slug:
            raise ValueError("Method name must contain at least one letter or number.")
        return slug

    def save(self, name: str, content: str, *, metadata: dict[str, Any] | None = None) -> Path:
        """Save a method. Existing names are versioned rather than overwritten."""
        slug = self._slug(name)
        versions = sorted(self.directory.glob(f"{slug}.v*.json"))
        version = max((int(path.stem.rsplit('.v', 1)[1]) for path in versions), default=0) + 1
        path = self.directory / f"{slug}.v{version}.json"
        payload = {
            "name": name,
            "version": version,
            "content": content,
            "metadata": metadata or {},
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def list_methods(self) -> list[dict[str, Any]]:
        """Return the latest saved version for each method."""
        latest: dict[str, dict[str, Any]] = {}
        for path in sorted(self.directory.glob("*.v*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            key = self._slug(payload["name"])
            if key not in latest or payload["version"] > latest[key]["version"]:
                latest[key] = payload
        return sorted(latest.values(), key=lambda item: item["name"].lower())
