"""Page text with an exact box for every character.

Detection runs on plain strings; this module keeps the mapping from each string
offset back to a character box so a match becomes a precise rectangle.
"""

from __future__ import annotations

from dataclasses import dataclass

import pymupdf

from unleak.core.contracts import Box


@dataclass
class PageText:
    number: int  # 1-based
    text: str
    boxes: list[Box | None]  # one per character of ``text``; None for line breaks
    lines: list[int]  # line index per character, for splitting multi-line matches

    def boxes_for(self, start: int, end: int, whole_lines: bool = False) -> list[Box]:
        """One box per line covered by text[start:end]; with ``whole_lines``, each box spans
        its whole line, so its width says nothing about the length of the text."""
        by_line: dict[int, list[Box]] = {}
        for i in range(start, end):
            box = self.boxes[i]
            if box is not None:
                by_line.setdefault(self.lines[i], []).append(box)
        if whole_lines:
            for i, box in enumerate(self.boxes):
                if box is not None and self.lines[i] in by_line:
                    by_line[self.lines[i]].append(box)
        out = []
        for line in sorted(by_line):
            bs = by_line[line]
            out.append(Box(x0=min(b.x0 for b in bs), y0=min(b.y0 for b in bs),
                           x1=max(b.x1 for b in bs), y1=max(b.y1 for b in bs)))
        return out


def page_text(page: pymupdf.Page, clip: pymupdf.Rect | None = None) -> PageText:
    raw = page.get_text("rawdict", clip=clip, flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    chars: list[str] = []
    boxes: list[Box | None] = []
    lines: list[int] = []
    line_no = 0
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    x0, y0, x1, y1 = ch["bbox"]
                    chars.append(ch["c"])
                    boxes.append(Box(x0=x0, y0=y0, x1=x1, y1=y1))
                    lines.append(line_no)
            chars.append("\n")
            boxes.append(None)
            lines.append(line_no)
            line_no += 1
    return PageText(number=page.number + 1, text="".join(chars), boxes=boxes, lines=lines)


def part_name(page_number: int) -> str:
    return f"page:{page_number}"


def page_of(part: str) -> int | None:
    """Page number of a page part: "page:N" (text layer) or "scan:N" (read by OCR)."""
    if part.startswith(("page:", "scan:")):
        return int(part.split(":", 1)[1])
    return None
