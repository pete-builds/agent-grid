"""Split a timestamped transcript into overlapping passages that keep their start time.

The transcript fetcher returns lines like ``[12:34] some words``. Each passage
remembers the timestamp of its first line, so a search hit can link straight to
that moment in the video.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_STAMP = re.compile(r"^\[(?:(\d+):)?(\d{1,2}):(\d{2})\]\s*")


@dataclass(frozen=True)
class Passage:
    index: int
    start_seconds: int
    text: str


def _seconds(match: re.Match[str]) -> int:
    hours = int(match.group(1) or 0)
    return hours * 3600 + int(match.group(2)) * 60 + int(match.group(3))


def _clean(text: str) -> str:
    return " ".join(text.replace("﻿", " ").replace(" ", " ").split())


def chunk_transcript(
    transcript: str, target_words: int = 160, overlap_words: int = 30
) -> list[Passage]:
    """Group transcript lines into passages of about `target_words` words.

    Consecutive passages share about `overlap_words` words so a sentence cut at a
    boundary is still findable. Text without timestamps is treated as one line at 0s.
    """
    words: list[tuple[str, int]] = []  # (word, start second of its line)
    current = 0
    for line in transcript.splitlines():
        m = _STAMP.match(line)
        if m:
            current = _seconds(m)
            line = line[m.end() :]
        for w in _clean(line).split():
            words.append((w, current))

    passages: list[Passage] = []
    step = max(1, target_words - overlap_words)
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start : start + target_words]
        if not window:
            break
        passages.append(Passage(i, window[0][1], " ".join(w for w, _ in window)))
        if start + target_words >= len(words):
            break
    return passages
