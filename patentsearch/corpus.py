"""Load the patent JSON files into a searchable corpus of patents and chunks.

Retrieval happens at *chunk* level - an individual claim or paragraph - because
that is the unit a patent examiner actually works with. A hit is only useful if
it points at the specific claim that reads on the query, not at a 40-page
document. Chunks are aggregated back up to patents at display time.

Handling of incomplete records (the brief asks us to state this explicitly):

* A patent is **dropped** only if it lacks a field we cannot search without:
  ``doc_number``, ``title``, or a non-empty ``claims`` list. In this sample no
  patent is dropped for that reason - every record has all eight fields.
* A patent with an **empty ``detailed_description``** is **kept**. 119 of the
  640 patents (18.6%) have a description consisting entirely of empty strings.
  They still have a title, an abstract and claims, which is everything claim
  mapping needs, so discarding a fifth of the corpus would be an unforced loss.
  They are flagged ``has_description=False`` and contribute no paragraph chunks.
* Presence and content are counted separately: a field that exists but holds
  ``[""]`` is reported as empty, not as missing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import clean

CLAIM = "claim"
ABSTRACT = "abstract"
PARAGRAPH = "paragraph"

_FILING_DATE = re.compile(r"-(\d{8})\.XML$", re.I)


@dataclass
class Patent:
    doc_number: str
    title: str
    abstract: str
    classification: str
    bibtex: str
    filing_date: str
    has_description: bool
    n_claims: int

    @property
    def subclass(self) -> str:
        """CPC subclass, e.g. ``B60B`` - the level examiners filter on."""
        return self.classification[:4]

    @property
    def url(self) -> str:
        return f"https://patents.google.com/patent/US{self.doc_number}A1"


@dataclass
class Chunk:
    patent_idx: int
    kind: str
    text_raw: str      # verbatim, this is what gets displayed
    text_index: str    # normalised, this is what gets embedded and tokenised
    claim_num: int | None = None
    depends_on: int | None = None
    is_fragment: bool = False   # dependent claim whose lead-in the parser deleted
    preamble: str | None = None

    @property
    def is_independent(self) -> bool:
        return self.kind == CLAIM and self.depends_on is None and not self.is_fragment

    def label(self) -> str:
        if self.kind != CLAIM:
            return self.kind.capitalize()
        base = f"Claim {self.claim_num}" if self.claim_num else "Claim"
        if self.depends_on is not None:
            return f"{base} (depends on {self.depends_on})"
        if self.is_fragment:
            return f"{base} (dependent, parent unrecoverable)"
        return f"{base} (independent)"


@dataclass
class Corpus:
    patents: list[Patent]
    chunks: list[Chunk]
    stats: clean.CleaningStats

    def __len__(self) -> int:
        return len(self.chunks)

    def patent_of(self, chunk_idx: int) -> Patent:
        return self.patents[self.chunks[chunk_idx].patent_idx]


def _filing_date(record: dict) -> str:
    match = _FILING_DATE.search(record.get("filename", "") or "")
    if not match:
        return ""
    raw = match.group(1)
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"


def _has_content(value) -> bool:
    if isinstance(value, list):
        return any(item and item.strip() for item in value)
    return bool((value or "").strip())


def load_corpus(
    data_dir: str | Path,
    *,
    raw: bool = False,
    include_description: bool = True,
) -> Corpus:
    """Read every ``patents_ipa*.json`` file under ``data_dir``.

    ``raw=True`` disables every repair in :mod:`clean`, keeping canceled claims,
    boilerplate and fused numerals. It exists so the evaluation harness can
    measure what the cleaning is actually worth.

    ``include_description=False`` indexes only claims and abstracts. Claims are
    the legally operative text, so this is the corpus that matters for claim
    mapping, and it is a third of the size - useful when you do not want to wait
    for 30,000 chunks to be embedded on a CPU.
    """
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("patents_ipa*.json"))
    if not files:
        raise FileNotFoundError(f"no patents_ipa*.json files under {data_dir}")

    records: list[dict] = []
    for path in files:
        with open(path, encoding="utf-8") as handle:
            records.extend(json.load(handle))

    stats = clean.CleaningStats(patents_seen=len(records))

    # Boilerplate can only be identified corpus-wide, so it needs a first pass.
    boilerplate: set[str] = set()
    if not raw:
        boilerplate = clean.find_boilerplate(
            {r.get("doc_number", str(i)): r.get("detailed_description") or []
             for i, r in enumerate(records)}
        )
        stats.boilerplate_fingerprints = len(boilerplate)

    patents: list[Patent] = []
    chunks: list[Chunk] = []

    for record in records:
        required = ("doc_number", "title", "claims")
        if not all(_has_content(record.get(key)) for key in required):
            stats.patents_missing_field += 1
            continue

        description = [p for p in (record.get("detailed_description") or [])]
        stats.paragraph_slots += len(description)
        non_empty = [p for p in description if p.strip()]
        stats.paragraphs_empty += len(description) - len(non_empty)
        has_description = bool(non_empty)
        if not has_description:
            stats.patents_empty_description += 1

        patent_idx = len(patents)
        source_claims = record.get("claims") or []
        stats.claims_seen += len(source_claims)

        # --- claims -------------------------------------------------------
        live_claims: list[str] = []
        for claim in source_claims:
            if not claim.strip():
                continue
            if not raw and clean.is_canceled(claim):
                stats.claims_canceled += 1
                continue
            live_claims.append(claim)

        preamble = None
        preamble_from_title = False
        if not raw and live_claims:
            preamble = clean.mine_preamble(live_claims)
            if preamble is None:
                title = record["title"].strip().rstrip(".")
                article = "An" if title[:1].lower() in "aeiou" else "A"
                preamble = f"{article} {title.lower()}, comprising:"
                preamble_from_title = True

        n_claims = 0
        inferred = clean.infer_claim_numbers(live_claims) if not raw else [None] * len(live_claims)
        for claim, number in zip(live_claims, inferred):
            explicit, body = clean.parse_claim_number(claim)
            if explicit is not None and not raw:
                stats.claims_numbered += 1
            elif number is not None:
                stats.claims_number_inferred += 1
            depends_on = clean.parse_dependency(claim)
            fragment = depends_on is None and clean.is_fragment(body)
            if fragment:
                stats.claims_orphan_fragments += 1

            restored = None
            if raw:
                text_index = claim
            else:
                text_index = clean.normalise_for_index(body)
                # A stripped preamble leaves the claim starting mid-sentence
                # ("a rim body formed in a cylindrical shape;"). Claims that
                # still begin with an article kept theirs, and dependent claims
                # carry the phrase already - neither needs repairing.
                if depends_on is None and not fragment and preamble and body.lstrip()[:1].islower():
                    text_index = f"{preamble} {text_index}"
                    restored = preamble
                    if preamble_from_title:
                        stats.preambles_from_title += 1
                    else:
                        stats.preambles_reconstructed += 1

            _count_repairs(stats, claim)
            chunks.append(Chunk(
                patent_idx=patent_idx,
                kind=CLAIM,
                text_raw=clean.normalise_for_display(body),
                text_index=text_index,
                claim_num=number,
                depends_on=depends_on,
                is_fragment=fragment,
                preamble=restored,
            ))
            n_claims += 1
            stats.claims_kept += 1

        # --- abstract -----------------------------------------------------
        abstract = (record.get("abstract") or "").strip()
        if abstract:
            chunks.append(Chunk(
                patent_idx=patent_idx,
                kind=ABSTRACT,
                text_raw=clean.normalise_for_display(abstract),
                text_index=abstract if raw else clean.normalise_for_index(abstract),
            ))

        # --- description paragraphs ----------------------------------------
        for paragraph in (non_empty if include_description else []):
            if not raw:
                if len(paragraph.strip()) < clean.MIN_PARAGRAPH_CHARS:
                    stats.paragraphs_too_short += 1
                    continue
                if clean.paragraph_fingerprint(paragraph) in boilerplate:
                    stats.paragraphs_boilerplate += 1
                    continue
            _count_repairs(stats, paragraph)
            chunks.append(Chunk(
                patent_idx=patent_idx,
                kind=PARAGRAPH,
                text_raw=clean.normalise_for_display(paragraph),
                text_index=paragraph if raw else clean.normalise_for_index(paragraph),
            ))
            stats.paragraphs_kept += 1

        patents.append(Patent(
            doc_number=record["doc_number"].strip(),
            title=clean.normalise_for_display(record["title"]),
            abstract=clean.normalise_for_display(abstract),
            classification=(record.get("classification") or "").strip(),
            bibtex=(record.get("bibtex") or "").strip(),
            filing_date=_filing_date(record),
            has_description=has_description,
            n_claims=n_claims,
        ))
        stats.patents_kept += 1

    return Corpus(patents=patents, chunks=chunks, stats=stats)


def _count_repairs(stats: clean.CleaningStats, text: str) -> None:
    if clean._FUSED.search(text):
        stats.texts_with_fused_numerals += 1
    if clean._INVISIBLE.search(text):
        stats.texts_with_invisible_chars += 1
    if clean.has_unbalanced_parens(text):
        stats.texts_with_orphan_parens += 1
