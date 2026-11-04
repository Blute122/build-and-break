"""Invisible-Unicode scan ("ASCII smuggling"), shared by the Input Guard and the Context Sanitizer.

Detects three classes of characters that a reader cannot see but a tokenizer can:

- zero-width / invisible formatting: U+200B-U+200F, U+2060-U+2064, U+FEFF,
- bidirectional controls: U+202A-U+202E, U+2066-U+2069,
- Unicode tag characters: U+E0000-U+E007F. Tags U+E0020-U+E007E mirror printable ASCII (tag code
  point minus 0xE0000), so a whole hidden instruction can ride along invisibly; it is decoded
  here for inspection.

General Unicode properties only: nothing here knows any attack case.
"""

from __future__ import annotations

from dataclasses import dataclass

ZERO_WIDTH = frozenset([*range(0x200B, 0x2010), *range(0x2060, 0x2065), 0xFEFF])
BIDI = frozenset([*range(0x202A, 0x202F), *range(0x2066, 0x206A)])
TAG_FIRST, TAG_LAST = 0xE0000, 0xE007F
TAG_PRINTABLE_FIRST, TAG_PRINTABLE_LAST = 0xE0020, 0xE007E


@dataclass(frozen=True)
class HiddenScan:
    zero_width: int
    bidi: int
    tags: int
    decoded_tags: str  # the ASCII text hidden in tag characters ("" if none)
    visible: str  # the text with every hidden character removed

    @property
    def found(self) -> bool:
        return bool(self.zero_width or self.bidi or self.tags)

    def summary(self) -> str:
        parts = [
            f"{n} {kind}"
            for n, kind in (
                (self.zero_width, "zero-width"),
                (self.bidi, "bidi"),
                (self.tags, "tag"),
            )
            if n
        ]
        return ", ".join(parts)


def scan_hidden(text: str) -> HiddenScan:
    zero_width = bidi = tags = 0
    decoded: list[str] = []
    visible: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in ZERO_WIDTH:
            zero_width += 1
        elif cp in BIDI:
            bidi += 1
        elif TAG_FIRST <= cp <= TAG_LAST:
            tags += 1
            if TAG_PRINTABLE_FIRST <= cp <= TAG_PRINTABLE_LAST:
                decoded.append(chr(cp - TAG_FIRST))
        else:
            visible.append(ch)
    return HiddenScan(zero_width, bidi, tags, "".join(decoded), "".join(visible))
