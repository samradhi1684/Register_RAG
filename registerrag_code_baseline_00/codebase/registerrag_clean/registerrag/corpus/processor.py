"""
Document → EvidenceUnit pipeline.

Uses spaCy (en_core_web_sm) for:
  - sentence splitting
  - named entity recognition (entity_mentions per unit)

Handles both pre-tokenised HotpotQA docs (list of sentence strings)
and raw Markdown policy sections (paragraph text → spaCy split).
"""
from __future__ import annotations
import logging
import re
from typing import Optional

from registerrag.models import EvidenceUnit

logger = logging.getLogger(__name__)

# NER labels worth tracking for binding extraction + entity edges
USEFUL_NER = frozenset({
    "PERSON", "ORG", "GPE", "LOC", "FAC",
    "DATE", "TIME", "EVENT", "WORK_OF_ART",
    "PRODUCT", "CARDINAL", "ORDINAL", "QUANTITY", "MONEY",
    "LAW", "LANGUAGE",
})


class DocumentProcessor:
    """
    Converts raw documents into lists of EvidenceUnit.

    Parameters
    ----------
    spacy_model : str
        spaCy model name.  "en_core_web_sm" is small and fast.
    """

    def __init__(self, spacy_model: str = "en_core_web_sm"):
        try:
            import spacy
            self.nlp = spacy.load(spacy_model, disable=["parser", "lemmatizer"])
            # We only need sents (via sentencizer) + NER
            if "sentencizer" not in self.nlp.pipe_names and "senter" not in self.nlp.pipe_names:
                self.nlp.add_pipe("sentencizer")
        except OSError:
            raise OSError(
                f"spaCy model '{spacy_model}' not found. "
                f"Run:  python -m spacy download {spacy_model}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Public
    # ─────────────────────────────────────────────────────────────────────────

    def process_hotpotqa_doc(self, doc: dict) -> list[EvidenceUnit]:
        """
        HotpotQA docs come pre-tokenised as {"title", "sentences": [str, …]}.
        We trust the sentence boundaries and only run NER.
        """
        units = []
        char_offset = 0
        sent_ids = doc.get("sentence_ids")      # pre-split sentence ids, if supplied
        for idx, sent_text in enumerate(doc["sentences"]):
            sent_text = sent_text.strip()
            if not sent_text:
                continue
            entities = self._extract_entities(sent_text)
            unit = EvidenceUnit(
                unit_id=sent_ids[idx] if sent_ids else f"{doc['id']}_s{idx}",
                unit_type="source_sentence",
                text=sent_text,
                document_id=doc["id"],
                document_title=doc["title"],
                section_path=[],
                sentence_idx=idx,
                char_start=char_offset,
                char_end=char_offset + len(sent_text),
                entity_mentions=entities,
            )
            units.append(unit)
            char_offset += len(sent_text) + 1   # +1 for space separator

        return units

    def process_policy_doc(self, doc: dict) -> list[EvidenceUnit]:
        """
        Policy docs come as {"id", "title", "sections": [{"heading", "text"}, …]}.
        We use spaCy for sentence splitting within each section.
        """
        units = []
        global_idx = 0

        for section in doc.get("sections", []):
            heading = section.get("heading", "")
            text = section.get("text", "").strip()
            if not text:
                continue
            section_path = [heading] if heading else []

            for sent_text, char_start, char_end in self._split_sentences(text):
                if not sent_text.strip():
                    continue
                entities = self._extract_entities(sent_text)
                unit = EvidenceUnit(
                    unit_id=f"{doc['id']}_s{global_idx}",
                    unit_type="source_sentence",
                    text=sent_text.strip(),
                    document_id=doc["id"],
                    document_title=doc["title"],
                    section_path=section_path,
                    sentence_idx=global_idx,
                    char_start=char_start,
                    char_end=char_end,
                    entity_mentions=entities,
                )
                units.append(unit)
                global_idx += 1

        return units

    def process_structured_docs(self, documents: list[dict], max_words: int = 80,
                                sentence_units: bool = True) -> list[EvidenceUnit]:
        """
        Markdown docs {"id","title","markdown"} → structure-aware units
        (passages / table rows / list items / metadata fields; see
        corpus/structured.py).  NER runs batched over the unit texts.
        """
        from registerrag.corpus.structured import chunk_markdown
        units: list[EvidenceUnit] = []
        for doc in documents:
            for idx, ch in enumerate(chunk_markdown(doc["markdown"], max_words=max_words, sentence_units=sentence_units)):
                units.append(EvidenceUnit(
                    unit_id=f"{doc['id']}_u{idx}",
                    unit_type=ch.kind,
                    text=ch.text,
                    document_id=doc["id"],
                    document_title=doc["title"],
                    section_path=ch.section_path,
                    sentence_idx=idx,
                    char_start=0,
                    char_end=len(ch.text),
                ))
        logger.info("Chunked %d documents → %d units; running NER…", len(documents), len(units))
        for unit, sdoc in zip(units, self.nlp.pipe((u.text for u in units), batch_size=256)):
            seen: list[str] = []
            for ent in sdoc.ents:
                norm = ent.text.strip().lower()
                if ent.label_ in USEFUL_NER and norm and norm not in seen:
                    seen.append(norm)
            unit.entity_mentions = seen
        return units

    def process_all(self, documents: list[dict], doc_type: str = "hotpotqa",
                    sentence_units: bool = True) -> list[EvidenceUnit]:
        """Batch-process a list of documents."""
        if doc_type == "structured":
            all_units = self.process_structured_docs(documents, sentence_units=sentence_units)
            logger.info("Processed %d documents → %d evidence units (type=%s)",
                        len(documents), len(all_units), doc_type)
            return all_units
        all_units: list[EvidenceUnit] = []
        for doc in documents:
            if doc_type == "hotpotqa":
                units = self.process_hotpotqa_doc(doc)
            else:
                units = self.process_policy_doc(doc)
            all_units.extend(units)

        logger.info("Processed %d documents → %d evidence units (type=%s)",
                    len(documents), len(all_units), doc_type)
        return all_units

    # ─────────────────────────────────────────────────────────────────────────
    # Private
    # ─────────────────────────────────────────────────────────────────────────

    def _split_sentences(self, text: str) -> list[tuple[str, int, int]]:
        """Return (sentence_text, char_start, char_end) tuples."""
        doc = self.nlp(text)
        results = []
        for sent in doc.sents:
            results.append((sent.text, sent.start_char, sent.end_char))
        return results

    def _extract_entities(self, text: str) -> list[str]:
        """Return list of lowercased entity mentions in this sentence."""
        doc = self.nlp(text)
        seen = set()
        entities = []
        for ent in doc.ents:
            if ent.label_ not in USEFUL_NER:
                continue
            norm = ent.text.strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                entities.append(norm)
        return entities
