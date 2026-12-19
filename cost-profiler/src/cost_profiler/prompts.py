"""Prompt fingerprints: compare prompts without keeping their text.

A prompt's UTF-8 bytes are cut into blocks that double in size up to 4 KB (about 1K tokens,
the grain of providers' caches) and stay at 4 KB after that: [0, 256), [256, 512), [512, 1K),
[1K, 2K), [2K, 4K), [4K, 8K), [8K, 12K) and so on. Each block is hashed. Two prompts share a prefix up to
the end of their last matching block from the start, which is what a provider's prefix
cache needs. Blocks that match again after the first difference show a small piece that
changes on every call (a timestamp, a request id) in front of content that repeats: moving
that piece to the end would let the cache match the rest.

Fingerprints are computed when the logs are read; the text is never stored. Clients who
do not log prompts can log the fingerprint instead (see `fingerprint_field`).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

FIRST_BLOCK = 256
MAX_BLOCK = 4096
DIGEST_BYTES = 4          # a false match between two given blocks has odds of 1 in 4 billion
BYTES_PER_TOKEN = 4       # rough size of a token in English text and JSON, for estimates only


def _next(end: int) -> int:
    return end * 2 if end < MAX_BLOCK else end + MAX_BLOCK


def block_end(position: int) -> int:
    """End of the full-size block that contains byte `position`."""
    end = FIRST_BLOCK
    while end <= position:
        end = _next(end)
    return end


def block_bounds(size: int) -> list[tuple[int, int]]:
    bounds, start, end = [], 0, FIRST_BLOCK
    while start < size:
        bounds.append((start, min(end, size)))
        start, end = end, _next(end)
    return bounds


def fingerprint(text: str) -> tuple[int, tuple[str, ...]]:
    data = text.encode("utf-8")
    blocks = tuple(hashlib.blake2b(data[a:b], digest_size=DIGEST_BYTES).hexdigest()
                   for a, b in block_bounds(len(data)))
    return len(data), blocks


def fingerprint_field(text: str) -> str:
    """A compact string to log in place of the prompt, read back as the `prompt_fp` field:
    "<bytes>:<hash>,<hash>,..."."""
    size, blocks = fingerprint(text)
    return f"{size}:{','.join(blocks)}"


def parse_fingerprint_field(value: Any) -> tuple[int, tuple[str, ...]] | None:
    if not isinstance(value, str) or ":" not in value:
        return None
    size_text, _, blocks_text = value.partition(":")
    try:
        size = int(size_text)
    except ValueError:
        return None
    blocks = tuple(b for b in blocks_text.split(",") if b)
    if size < 0 or len(blocks) != len(block_bounds(size)):
        return None
    return size, blocks


def _part_text(part: Any) -> str | None:
    if part is None:
        return None
    if isinstance(part, str):
        return part if part.strip() not in ("", "{}", "[]", "null") else None
    if isinstance(part, (dict, list)) and not part:
        return None
    return json.dumps(part, ensure_ascii=False, separators=(",", ":"))


def prompt_text(*parts: Any) -> str | None:
    """One canonical string for what was sent (system part first, then messages), the same
    way for every row of a source, so two rows compare byte for byte."""
    texts = [t for t in (_part_text(p) for p in parts) if t is not None]
    return "\n".join(texts) if texts else None


def prompt_fields(*parts: Any, logged_fingerprint: Any = None) -> dict[str, Any]:
    """UsageRecord fields from prompt text, or from a logged fingerprint when there is no text."""
    text = prompt_text(*parts)
    parsed = fingerprint(text) if text is not None else parse_fingerprint_field(logged_fingerprint)
    if parsed is None:
        return {}
    return {"prompt_bytes": parsed[0], "prompt_blocks": parsed[1]}


@dataclass(frozen=True)
class Overlap:
    shared_prefix: int   # bytes from the start that match
    rematched: int       # bytes in later blocks that match again after the first difference
    identical: bool


def overlap(a_bytes: int, a_blocks: tuple[str, ...], b_bytes: int, b_blocks: tuple[str, ...]) -> Overlap:
    if a_bytes == b_bytes and a_blocks == b_blocks:
        return Overlap(a_bytes, 0, True)
    a_bounds, b_bounds = block_bounds(a_bytes), block_bounds(b_bytes)
    prefix, rematched, broken = 0, 0, False
    for index in range(min(len(a_blocks), len(b_blocks))):
        same = a_bounds[index] == b_bounds[index] and a_blocks[index] == b_blocks[index]
        size = a_bounds[index][1] - a_bounds[index][0]
        if same and not broken:
            prefix += size
        elif same:
            rematched += size
        else:
            broken = True
    return Overlap(prefix, rematched, False)


def tokens(byte_count: float) -> int:
    return int(byte_count / BYTES_PER_TOKEN)
