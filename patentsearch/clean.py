"""Text normalisation for patent XML->JSON exports.

The JSON we are given was produced by an XML parser that damaged the text in
several specific, repeatable ways. Every function here fixes exactly one of
those defects and reports how often it fired, so the effect of the ingest layer
is measurable rather than assumed (see ``python -m patentsearch.cli stats`` and ``eval/results.md``).

Design rule: **no repair may change a word the applicant filed.** Every chunk
keeps two versions - ``text_raw`` for display and ``text_index`` for BM25 and the
encoder - and the rewriting rules only ever touch ``text_index``. In a legal
setting the words shown have to be the words filed. The single exception is
:func:`repair_parens`, which removes brackets left stranded by the export and so
never existed in the filing either way.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# A paragraph must repeat across at least this many distinct patents before we
# treat it as cross-document boilerplate. An absolute count, not a percentage:
# in this 640-patent sample the most repeated paragraph appears in 15 patents
# (2.3%), so a ">5% of corpus" rule would remove nothing at all. Scale this with
# the corpus size, not with the ratio.
BOILERPLATE_MIN_PATENTS = 5

# Paragraphs shorter than this are figure captions and section headers
# ("FIG. 1 is a perspective view."), which add noise to retrieval.
MIN_PARAGRAPH_CHARS = 100


# --------------------------------------------------------------------------
# 1. Invisible characters
# --------------------------------------------------------------------------
# U+2062 INVISIBLE TIMES appears 403 times in this corpus, plus assorted
# zero-width and format characters. They silently fuse adjacent tokens - worse
# than visible noise, because you cannot see them in a diff.
_INVISIBLE = re.compile(r"[⁠-⁤​-‏﻿­]")


def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", text)


# --------------------------------------------------------------------------
# 2. Fused reference numerals
# --------------------------------------------------------------------------
# The parser dropped the whitespace around drawing reference numerals, giving
# "the first cover element13is arranged" and "conventional wheel assembly210is".
# This affects 73% of description paragraphs (but only 0.3% of claims).
#
# We *split* rather than delete. Deleting the digits looks harmless until you
# notice this corpus is about wheels and tyres: "125/65R19" would become
# "125/65R", destroying a real search term. Splitting is loss-free, and the
# BM25 tokeniser drops bare numeric tokens anyway.
#
# The leading word must be >=3 letters so that tyre size codes (R19, R20),
# chemical formulae (CO2) and classification codes (B60B104FI) are left alone.
_FUSED = re.compile(r"\b([A-Za-z]{3,})(\d{1,4})([A-Za-z]*)\b")


def _split_fused(match: re.Match) -> str:
    word, numeral, tail = match.groups()
    if len(tail) == 1:
        # A one-letter tail is part of the numeral itself: "section20B".
        return f"{word} {numeral}{tail}"
    return f"{word} {numeral} {tail}".rstrip()


def split_fused_numerals(text: str) -> str:
    return _FUSED.sub(_split_fused, text)


# --------------------------------------------------------------------------
# 3. Orphan parentheses
# --------------------------------------------------------------------------
# The same parser removed reference numerals that sat inside brackets but left
# the brackets behind, leaving text that no longer balances: "a semicircular
# plate (" or "a loss modulus E''( a second layer comprising ...". 175 claims
# (1.7%) and 91 paragraphs are affected.
#
# This is the one repair that also applies to the displayed text. A dangling
# bracket is not something the applicant filed - it is damage introduced between
# the filing and us - so showing it would misrepresent the document just as much
# as hiding a real word would.
_EMPTY_PARENS = re.compile(r"\(\s*\)")
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([,;.])")


def has_unbalanced_parens(text: str) -> bool:
    return text.count("(") != text.count(")")


def repair_parens(text: str) -> str:
    """Drop bracket characters that have no partner, keeping everything else."""
    text = _EMPTY_PARENS.sub("", text)
    if not has_unbalanced_parens(text):
        return text

    keep = [True] * len(text)
    open_positions: list[int] = []
    for i, char in enumerate(text):
        if char == "(":
            open_positions.append(i)
        elif char == ")":
            if open_positions:
                open_positions.pop()
            else:
                keep[i] = False
    for i in open_positions:
        keep[i] = False

    repaired = "".join(c for c, k in zip(text, keep) if k)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", repaired)


# --------------------------------------------------------------------------
# 4. Claim numbering and status
# --------------------------------------------------------------------------
_CANCELED = re.compile(r"\(cancell?ed\)", re.I)  # 1 of the 167 uses "cancelled"
_CLAIM_NUMBER = re.compile(r"^\s*(\d+)\s*\.\s*")
_DEPENDS_ON = re.compile(r"\b(?:of|in|to|with)\s+claim\s+(\d+)", re.I)

# Dependent claims survived the parser intact and name the invention in the
# patent's own words: "2 . The tire assembly of claim 1 wherein ...".
_PREAMBLE_PHRASE = re.compile(
    r"^(?:The|A|An)\s+(.{3,80}?)\s+(?:of|in|according\s+to|as\s+claimed\s+in)\s+claim\s+\d+",
    re.I,
)


def is_canceled(claim: str) -> bool:
    return bool(_CANCELED.search(claim))


def parse_claim_number(claim: str) -> tuple[int | None, str]:
    """Split a leading ``"2 . "`` off a claim, returning (number, remainder)."""
    match = _CLAIM_NUMBER.match(claim)
    if not match:
        return None, claim
    return int(match.group(1)), claim[match.end():]


def parse_dependency(claim: str) -> int | None:
    match = _DEPENDS_ON.search(claim)
    return int(match.group(1)) if match else None


def infer_claim_numbers(claims: list[str]) -> list[int | None]:
    """Restore the claim numbers the parser dropped, using list position.

    7,244 of 10,578 claims kept their ``"2 . "`` prefix; the rest lost it. Claim
    numbers are sequential and the list preserves order, so a missing number can
    be read off its neighbours: if entry *i-1* is claim 7 and entry *i+1* is
    claim 9, entry *i* is claim 8. Where the arithmetic disagrees with the next
    known number - canceled ranges such as "1 - 5 . (canceled)" occupy one slot
    but consume five numbers - we leave it unknown rather than guess.
    """
    numbers: list[int | None] = []
    for claim in claims:
        match = _CLAIM_NUMBER.match(claim)
        numbers.append(int(match.group(1)) if match else None)

    known = [i for i, n in enumerate(numbers) if n is not None]
    if not known:
        return numbers

    for i, number in enumerate(numbers):
        if number is not None:
            continue
        before = [j for j in known if j < i]
        after = [j for j in known if j > i]
        if before:
            candidate = numbers[before[-1]] + (i - before[-1])
            if after and candidate >= numbers[after[0]]:
                continue  # a canceled range swallowed some numbers - do not guess
        elif after:
            # Nothing before it: count backwards from the first known number.
            candidate = numbers[after[0]] - (after[0] - i)
            if candidate < 1:
                continue
        else:
            continue
        numbers[i] = candidate
    return numbers


# A claim that begins mid-sentence is a dependent claim whose entire lead-in
# ("8 . The pneumatic tire according to claim 6 , wherein") was dropped, not an
# independent claim. Prefixing a preamble onto one of these would be wrong.
_FRAGMENT_OPENING = re.compile(r"^\s*(?:wherein|whereby|the|said|in which)\b", re.I)


def is_fragment(claim_body: str) -> bool:
    return bool(_FRAGMENT_OPENING.match(claim_body))


def mine_preamble(claims: list[str]) -> str | None:
    """Recover an independent claim's preamble from its dependent claims.

    The parser stripped the preamble off independent claims: claim 1 of
    20240059096 begins "a rim body formed in a cylindrical shape;" with no
    "1. A wheel assembly, comprising:". 585 of 640 first claims are affected.

    The dependent claims still carry it, so we take the most frequent noun
    phrase they use to refer back. That beats falling back to the title, which
    is often a bare word like "SPOKE".
    """
    phrases = Counter()
    for claim in claims:
        _, body = parse_claim_number(claim)  # drop the leading "2 . "
        match = _PREAMBLE_PHRASE.match(body.strip())
        if match:
            phrase = re.sub(r"\s+", " ", match.group(1)).strip().rstrip(",")
            if phrase and not phrase.lower().startswith("method of manufactur"):
                phrases[phrase.lower()] += 1
    if not phrases:
        return None
    best = phrases.most_common(1)[0][0]
    article = "An" if best[0] in "aeiou" else "A"
    return f"{article} {best}, comprising:"


# --------------------------------------------------------------------------
# 5. Cross-document boilerplate
# --------------------------------------------------------------------------
def paragraph_fingerprint(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.strip().lower()).encode()).hexdigest()


def find_boilerplate(
    paragraphs_by_patent: dict[str, list[str]],
    min_patents: int = BOILERPLATE_MIN_PATENTS,
) -> set[str]:
    """Fingerprints of paragraphs that recur verbatim across distinct filings.

    These are drafting boilerplate ("Variations in the present invention are
    possible ...") and the tyre-terminology definition blocks that several
    firms paste into every application. They match almost any query in the
    domain and crowd out the paragraphs that actually distinguish a patent.
    """
    seen: dict[str, set[str]] = defaultdict(set)
    for doc_number, paragraphs in paragraphs_by_patent.items():
        for paragraph in paragraphs:
            if len(paragraph.strip()) >= 40:
                seen[paragraph_fingerprint(paragraph)].add(doc_number)
    return {fp for fp, docs in seen.items() if len(docs) >= min_patents}


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
_WHITESPACE = re.compile(r"[ \t]+")


def normalise_for_display(text: str) -> str:
    """What the user sees: the filed words, minus artefacts of the XML export.

    Only damage is removed - invisible control characters and brackets left
    stranded by deleted reference numerals. No word is altered, reordered or
    dropped, so a claim shown here can be quoted against the filing.
    """
    return _WHITESPACE.sub(" ", repair_parens(strip_invisible(text))).strip()


def normalise_for_index(text: str) -> str:
    """What BM25 and the encoder see: display text, plus numeral splitting."""
    text = strip_invisible(text)
    text = split_fused_numerals(text)
    text = repair_parens(text)
    return _WHITESPACE.sub(" ", text).strip()


@dataclass
class CleaningStats:
    """Counters for every decision the ingest layer makes."""

    patents_seen: int = 0
    patents_kept: int = 0
    patents_missing_field: int = 0
    patents_empty_description: int = 0
    claims_seen: int = 0
    claims_canceled: int = 0
    claims_numbered: int = 0
    claims_number_inferred: int = 0
    claims_orphan_fragments: int = 0
    claims_kept: int = 0
    preambles_reconstructed: int = 0
    preambles_from_title: int = 0
    paragraph_slots: int = 0
    paragraphs_empty: int = 0
    paragraphs_too_short: int = 0
    paragraphs_boilerplate: int = 0
    paragraphs_kept: int = 0
    texts_with_fused_numerals: int = 0
    texts_with_invisible_chars: int = 0
    texts_with_orphan_parens: int = 0
    boilerplate_fingerprints: int = 0
    notes: list[str] = field(default_factory=list)

    def as_table(self) -> str:
        rows = [
            ("Patents", ""),
            ("  seen", self.patents_seen),
            ("  kept", self.patents_kept),
            ("  dropped (a required field was missing)", self.patents_missing_field),
            ("  kept but with no description text", self.patents_empty_description),
            ("Claims", ""),
            ("  seen", self.claims_seen),
            ("  dropped (canceled)", self.claims_canceled),
            ("  numbered in the source", self.claims_numbered),
            ("  number recovered from list position", self.claims_number_inferred),
            ("  dependent, lead-in unrecoverable", self.claims_orphan_fragments),
            ("  indexed", self.claims_kept),
            ("  preamble rebuilt from dependent claims", self.preambles_reconstructed),
            ("  preamble fell back to the title", self.preambles_from_title),
            ("Description paragraphs", ""),
            ("  slots in source JSON", self.paragraph_slots),
            ("  dropped (empty string)", self.paragraphs_empty),
            (f"  dropped (under {MIN_PARAGRAPH_CHARS} chars)", self.paragraphs_too_short),
            ("  dropped (cross-document boilerplate)", self.paragraphs_boilerplate),
            ("  indexed", self.paragraphs_kept),
            ("Repairs applied to indexed text", ""),
            ("  texts with fused reference numerals", self.texts_with_fused_numerals),
            ("  texts with invisible characters", self.texts_with_invisible_chars),
            ("  texts with orphan parentheses", self.texts_with_orphan_parens),
            ("  distinct boilerplate paragraphs found", self.boilerplate_fingerprints),
        ]
        width = max(len(str(label)) for label, _ in rows)
        lines = []
        for label, value in rows:
            if value == "":
                lines.append(f"\n{label}")
            else:
                lines.append(f"  {label.ljust(width)}  {value:>7,}")
        return "\n".join(lines).strip()
