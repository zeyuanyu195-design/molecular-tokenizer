"""Convenience API around the flat single-ID codec stack."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from connection_codec import decode as _decode  # noqa: E402


class Book:
    def __init__(self, path):
        raw = json.loads(Path(path).read_bytes())
        self._raw = raw

    def decode(self, ids):
        """ids: list[int] single-ID sequence -> canonical SMILES (or None on failure)."""
        try:
            return _decode(list(ids), self._raw)
        except Exception:
            return None


if __name__ == "__main__":
    import gzip
    book = Book(sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "data" / "dictionary.json"))
    with gzip.open(HERE.parent / "data" / "ids.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            cid, ids = json.loads(line)
            print(cid, book.decode(ids))
            break
