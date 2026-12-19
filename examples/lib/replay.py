"""Replay of recorded calls, looked up by the SHA-256 of the prompt's token IDs.

A recording keeps one file per call, at <folder>/calls/<key>.json, where key = key_of(prompt token IDs). Replay
answers only a call it has recorded under exactly those IDs. A prompt that differs by one token is a miss: it
raises ReplayMiss, and nothing is answered in its place. Interface frozen by chapter 1.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

RECORDED = Path(__file__).resolve().parents[1] / "data" / "recorded"  # examples/data/: the examples run from their own folder


class ReplayMiss(LookupError):
    """No recorded call matches these prompt tokens."""


def key_of(token_ids: list[int]) -> str:
    """SHA-256 over the token IDs as little-endian unsigned 32-bit integers."""
    return hashlib.sha256(struct.pack(f"<{len(token_ids)}I", *token_ids)).hexdigest()


class Replay:
    """Recorded calls from one recording. Give the recording's name (the book's copy) or a folder (scratch)."""

    def __init__(self, name: str | None = None, folder: str | Path | None = None):
        if (name is None) == (folder is None):
            raise ValueError("give exactly one of name or folder")
        self.folder = Path(folder) if folder is not None else RECORDED / name
        self.calls_dir = self.folder / "calls"

    def lookup(self, token_ids: list[int]) -> dict:
        key = key_of(token_ids)
        path = self.calls_dir / f"{key}.json"
        if not path.is_file():
            raise ReplayMiss(f"no recorded call for prompt {key[:12]} in {self.folder.name}")
        call = json.loads(path.read_text(encoding="utf-8"))
        if call.get("key") != key:
            raise ValueError(f"call file {key[:12]} holds another key; the recording is damaged")
        return call

    def answer(self, token_ids: list[int]) -> str:
        return self.lookup(token_ids)["reply"]

    def __len__(self) -> int:
        return sum(1 for _ in self.calls_dir.glob("*.json")) if self.calls_dir.is_dir() else 0


def check_recording(name: str, token_ids_of) -> tuple[int, int, int]:
    """Rebuild each recorded call of the book's recording `name` with token_ids_of(call), and compare each rebuilt prompt
    with its call: (calls, prompt_tokens mismatches, keys not matched). The caller asserts the mismatches are zero."""
    calls = [json.loads(Path(p).read_text(encoding="utf-8")) for p in sorted((RECORDED / name / "calls").glob("*.json"))]
    count_bad = key_bad = 0
    for call in calls:
        ids = token_ids_of(call)
        count_bad += len(ids) != call["prompt_tokens"]
        key_bad += key_of(ids) != call["key"]
    return len(calls), count_bad, key_bad


def grammar_key(token_ids: list[int], grammar: str) -> str:
    """The queue's key for a call with a grammar: the prompt's key, with the grammar's SHA-256 added. A masked
    and a free call with one prompt therefore get two keys and two recorded files."""
    base = key_of(token_ids)
    return hashlib.sha256((base + hashlib.sha256(grammar.encode("utf-8")).hexdigest()).encode("ascii")).hexdigest()


def arm_key(token_ids: list[int], arm: str) -> str:
    """The key of a job with an arm: the prompt's key with the arm's SHA-256 added, so a cold and a warm call of one
    prompt get two keys. A job with no arm keeps its plain key."""
    base = key_of(token_ids)
    return hashlib.sha256((base + hashlib.sha256(arm.encode("utf-8")).hexdigest()).encode("ascii")).hexdigest()


def job_key(job: dict, token_ids: list[int]) -> str:
    """The queue's key for a job: a grammar's key, an arm's key, or the plain key (recordings/queue.py)."""
    if job.get("grammar"):
        return grammar_key(token_ids, job["grammar"])
    if job.get("arm"):
        return arm_key(token_ids, job["arm"])
    return key_of(token_ids)

