"""Text utilities tuned for legal prose (citations, section symbols, abbreviations)."""

from __future__ import annotations

import re

_ABBREVIATIONS = [
    "U.S.C.", "U.S.", "C.F.R.", "F. Supp.", "F.2d", "F.3d", "F.4th", "S. Ct.", "L. Ed.",
    "Cir.", "Inc.", "Corp.", "Co.", "Ltd.", "No.", "v.", "Art.", "Sec.", "Para.", "e.g.",
    "i.e.", "etc.", "Mr.", "Ms.", "Dr.", "Del.", "Cal.", "N.Y.", "App.", "Ch.", "Id.",
]
_PLACEHOLDER = "⁣"  # invisible separator used to protect abbreviation periods

_WORD = re.compile(r"[a-z0-9§]+(?:[.'][a-z0-9]+)*")

# Citation patterns: reporter cites, U.S.C./C.F.R. cites, and bare section references.
CITATION_PATTERNS = [
    re.compile(r"\b\d+\s+(?:U\.S\.|S\. ?Ct\.|F\.(?:2d|3d|4th)|F\. Supp\.(?: \dd)?|A\.\dd|"
               r"N\.E\.\dd|Cal\. Rptr\.)\s+\d+\b"),
    re.compile(r"\b\d+\s+(?:U\.S\.C\.|C\.F\.R\.)\s*§+\s*[\w.()-]+"),
    re.compile(r"§+\s*\d+[\w.()-]*"),
    re.compile(r"\b(?:Section|Clause|Article)\s+\d+(?:\.\d+)*(?:\([a-z0-9]+\))*", re.I),
]


def split_sentences(text: str) -> list[str]:
    protected = text
    for abbr in sorted(_ABBREVIATIONS, key=len, reverse=True):
        protected = protected.replace(abbr, abbr.replace(".", _PLACEHOLDER))
    # Decimal / numbered references like "7.2" contain no whitespace so are safe.
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(A-Z0-9§])", protected.strip())
    return [p.replace(_PLACEHOLDER, ".").strip() for p in parts if p.strip()]


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def extract_citations(text: str) -> set[str]:
    found: set[str] = set()
    for pat in CITATION_PATTERNS:
        for m in pat.finditer(text):
            found.add(re.sub(r"\s+", " ", m.group(0).strip()))
    return found


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def normalize(text: str) -> str:
    return " ".join(tokenize(text))
