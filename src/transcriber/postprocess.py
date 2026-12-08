"""Turn raw engine output into something downstream systems can rely on.

Steps, in order:
1. Clean text: collapse whitespace, fix spacing before punctuation, drop empty segments.
2. Collapse repetition loops: Whisper sometimes repeats one phrase many times over
   noise or music. A run of 3+ identical consecutive segments becomes one.
3. Flag low-confidence segments instead of deleting them: a consumer (search
   index, analytics, human review queue) can decide what to do with them.
4. Optional PII redaction (emails, card numbers, phone numbers) for transcripts
   that are stored or shared more widely than the audio.
5. Re-number segments and build the full text.
"""

from __future__ import annotations

import re

from .models import Segment

_SPACES = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,.!?;:])")

# Order matters: card numbers before phone numbers (a card number contains phone-like runs).
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("[EMAIL]", re.compile(r"\b[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}\b")),
    ("[CARD_NUMBER]", re.compile(r"\b(?:\d[ -]?){12,18}\d\b")),
    ("[PHONE]", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)|\d{2,4})[ .-]?\d{3}[ .-]?\d{3,4}\b")),
]

REPETITION_RUN = 3


def clean_text(text: str) -> str:
    text = _SPACES.sub(" ", text).strip()
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def redact(text: str) -> tuple[str, int]:
    total = 0
    for placeholder, pattern in _PII_PATTERNS:
        text, n = pattern.subn(placeholder, text)
        total += n
    return text, total


def postprocess(
    segments: list[Segment],
    low_confidence_threshold: float = 0.5,
    redact_pii: bool = False,
) -> list[Segment]:
    cleaned = []
    for seg in sorted(segments, key=lambda s: (s.start, s.end)):
        text = clean_text(seg.text)
        if text:
            cleaned.append(seg.model_copy(update={"text": text, "flags": list(seg.flags)}))

    result: list[Segment] = []
    for seg in _collapse_repetitions(cleaned):
        updates: dict = {}
        flags = seg.flags
        if seg.confidence is not None and seg.confidence < low_confidence_threshold:
            flags = [*flags, "low_confidence"]
        if redact_pii:
            text, hits = redact(seg.text)
            if hits:
                # Word-level text would leak what we just removed, so drop it.
                updates.update(text=text, words=None)
                flags = [*flags, "redacted"]
        updates.update(id=len(result), flags=flags)
        result.append(seg.model_copy(update=updates))
    return result


def _collapse_repetitions(segments: list[Segment]) -> list[Segment]:
    out: list[Segment] = []
    i = 0
    while i < len(segments):
        j = i
        key = segments[i].text.lower().strip(" .!?")
        while j + 1 < len(segments) and segments[j + 1].text.lower().strip(" .!?") == key:
            j += 1
        run = j - i + 1
        if run >= REPETITION_RUN:
            first, last = segments[i], segments[j]
            out.append(first.model_copy(update={
                "end": last.end,
                "words": None,
                "flags": [*first.flags, "repetition_collapsed"],
            }))
        else:
            out.extend(segments[i:j + 1])
        i = j + 1
    return out


def full_text(segments: list[Segment]) -> str:
    return " ".join(seg.text for seg in segments)
