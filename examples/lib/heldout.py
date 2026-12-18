"""The held-out log (plan line 700): one row per held-out read, in notes/heldout-log.md.

A row holds: chapter, example ID, claim, model, items (their count and a short key over their IDs), date, and the result
line as the example printed it. check_read refuses a read before it is made when the log already holds the same claim for
the same items, so a second read is never made silently; log_read appends the row after the read. Pure standard library:
the example imports lib first, and this module imports nothing from the rest of lib.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

BOOK = Path(__file__).resolve().parents[2]
LOG = BOOK / "notes" / "heldout-log.md"
COLUMNS = ("chapter", "example", "claim", "model", "items", "date", "result")
HEADER = "| " + " | ".join(COLUMNS) + " |"
RULE = "| " + " | ".join("---" for _ in COLUMNS) + " |"


class SecondRead(RuntimeError):
    """The log already holds this claim for these items: the held-out read is not made again."""


def items_key(item_ids) -> str:
    """A short key over the sorted item IDs: the same items always give the same key."""
    ids = sorted(str(i) for i in item_ids)
    if not ids:
        raise ValueError("a held-out read needs at least one item")
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()[:12]


def _items_cell(item_ids) -> str:
    return f"{len(list(item_ids))} ({items_key(item_ids)})"


def rows(path: Path = LOG) -> list[dict]:
    """The log's rows as dicts keyed by COLUMNS; an empty list if the log does not exist yet."""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or line in (HEADER, RULE):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != len(COLUMNS):
            raise ValueError(f"{path.name}: a row has {len(cells)} cells, not {len(COLUMNS)}: {line[:60]}")
        out.append(dict(zip(COLUMNS, cells)))
    return out


def check_read(claim: str, item_ids, path: Path = LOG) -> None:
    """Raise SecondRead if the log already holds this claim for these items. Call it before the read."""
    key = items_key(item_ids)
    for row in rows(path):
        if row["claim"] == claim and row["items"].endswith(f"({key})"):
            raise SecondRead(f"held-out claim {claim!r} was already read on these items (chapter {row['chapter']}, "
                             f"{row['example']}, {row['date']}); a second read is refused")


def log_read(chapter: str, example: str, claim: str, model: str, item_ids, result: str, date: str,
             path: Path = LOG) -> str:
    """Append one row for a read that has been made, and return the row. Refuses a second read (check_read first)."""
    check_read(claim, item_ids, path)
    cells = [chapter, example, claim, model, _items_cell(item_ids), date, result]
    for cell in cells:
        if "|" in cell or "\n" in cell:
            raise ValueError(f"a log cell may not hold a bar or a line break: {cell[:40]!r}")
    row = "| " + " | ".join(cells) + " |"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        path.write_text(HEADER + "\n" + RULE + "\n", encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row + "\n")
    return row
