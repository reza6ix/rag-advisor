import re
from collections import Counter


def clean_pdf_text(text: str) -> str:
    """Remove common PDF artifacts: page numbers, repeated headers/footers, junk characters."""
    text = _remove_non_printable(text)
    text = _remove_page_numbers(text)
    text = _remove_repeated_lines(text, min_occurrences=3)
    text = _normalize_whitespace(text)
    return text.strip()


def _remove_non_printable(text: str) -> str:
    # Keep standard ASCII printable + common whitespace; strip control chars and high-byte noise
    return re.sub(r"[^\x20-\x7E\n\r\t]", " ", text)


def _remove_page_numbers(text: str) -> str:
    # Patterns like "Page 1 of 10", "- 3 -", bare line with only a number
    patterns = [
        r"(?im)^\s*page\s+\d+\s+of\s+\d+\s*$",
        r"(?im)^\s*-\s*\d+\s*-\s*$",
        r"(?im)^\s*\d+\s*$",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text)
    return text


def _remove_repeated_lines(text: str, min_occurrences: int = 3) -> str:
    """Remove lines that appear >= min_occurrences times (headers/footers repeating on every page)."""
    lines = text.split("\n")
    stripped_lines = [l.strip() for l in lines]

    counts = Counter(l for l in stripped_lines if len(l) > 3)
    repeated = {line for line, count in counts.items() if count >= min_occurrences}

    cleaned = [
        line for line, stripped in zip(lines, stripped_lines) if stripped not in repeated
    ]
    return "\n".join(cleaned)


def _normalize_whitespace(text: str) -> str:
    # Collapse 3+ blank lines into 2, strip trailing spaces
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text
