"""
Hybrid BM25 + dense index over all EvidenceUnits.

Build once, search many times:
  bm25_index  : bm25s tokenised index
  faiss_index : flat inner-product index (L2-normalised → cosine)

HybridIndex.search() returns ranked (unit_id, score) pairs.
"""
from __future__ import annotations
import logging
import os
import pickle
from typing import Optional

import numpy as np

from registerrag.config import Config
from registerrag.models import EvidenceUnit

logger = logging.getLogger(__name__)


class HybridIndex:
    """
    Parameters
    ----------
    units : list of EvidenceUnit with embeddings already filled
    config : Config
    """

    def __init__(self, units: list[EvidenceUnit], config: Config):
        self.config = config
        self.units = units
        self.id_to_unit = {u.unit_id: u for u in units}
        self._unit_ids = [u.unit_id for u in units]

        logger.info("Building BM25 index over %d units…", len(units))
        self._bm25_retriever = self._build_bm25(units)

        logger.info("Building FAISS dense index over %d units…", len(units))
        self._faiss_index, self._embeddings = self._build_faiss(units)

    # ─────────────────────────────────────────────────────────────────────────
    # Public
    # ─────────────────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        query_embedding: Optional[np.ndarray] = None,
        top_k: int = 20,
    ) -> list[tuple[str, float]]:
        """
        Hybrid search.

        Returns
        -------
        list of (unit_id, score) sorted descending by hybrid score, length ≤ top_k
        """
        bm25_scores = self._bm25_search(query, top_n=top_k * 2)
        dense_scores = self._dense_search(query_embedding, top_n=top_k * 2)

        # union of candidates
        candidate_ids = set(bm25_scores.keys()) | set(dense_scores.keys())
        λ = self.config.hybrid_lambda
        combined: dict[str, float] = {}
        for uid in candidate_ids:
            b = bm25_scores.get(uid, 0.0)
            d = dense_scores.get(uid, 0.0)
            combined[uid] = λ * d + (1 - λ) * b

        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def search_within(
        self,
        query: str,
        query_embedding: Optional[np.ndarray],
        unit_ids: list[str],
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """
        Hybrid search restricted to `unit_ids` (e.g. one document / program).
        Same λ-mix as search(); both signals are normalised within the subset.
        """
        if not unit_ids:
            return []
        if not hasattr(self, "_pos"):
            self._pos = {u: i for i, u in enumerate(self._unit_ids)}
        idx = np.array([self._pos[u] for u in unit_ids if u in self._pos], dtype=np.int64)
        if not len(idx):
            return []
        import bm25s
        toks = bm25s.tokenize([query], return_ids=False, show_progress=False)[0]
        bm = self._bm25_retriever.get_scores(toks)[idx] if toks else np.zeros(len(idx))
        if bm.max() > 0:
            bm = bm / bm.max()
        dense = np.zeros(len(idx))
        if query_embedding is not None:
            q = query_embedding.astype(np.float32).reshape(-1)
            q = q / (np.linalg.norm(q) or 1.0)
            dense = (self._embeddings[idx] @ q + 1.0) / 2.0
        λ = self.config.hybrid_lambda
        combined = λ * dense + (1 - λ) * bm
        order = np.argsort(-combined)[:top_k]
        return [(self._unit_ids[int(idx[i])], float(combined[i])) for i in order]

    def get_unit(self, unit_id: str) -> Optional[EvidenceUnit]:
        return self.id_to_unit.get(unit_id)

    def get_embeddings(self) -> np.ndarray:
        """Return (N, D) embedding matrix for graph building."""
        return self._embeddings

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        # Save unit metadata (without embeddings — stored in FAISS)
        units_no_emb = []
        for u in self.units:
            d = u.to_dict()
            units_no_emb.append(d)
        with open(os.path.join(path, "units.pkl"), "wb") as f:
            pickle.dump(units_no_emb, f)
        # Save BM25
        with open(os.path.join(path, "bm25.pkl"), "wb") as f:
            pickle.dump(self._bm25_retriever, f)
        # Save FAISS
        import faiss
        faiss.write_index(self._faiss_index, os.path.join(path, "faiss.index"))
        np.save(os.path.join(path, "embeddings.npy"), self._embeddings)
        logger.info("Index saved to %s", path)

    @classmethod
    def load(cls, path: str, config: Config) -> "HybridIndex":
        import faiss
        with open(os.path.join(path, "units.pkl"), "rb") as f:
            unit_dicts = pickle.load(f)
        with open(os.path.join(path, "bm25.pkl"), "rb") as f:
            bm25 = pickle.load(f)
        faiss_index = faiss.read_index(os.path.join(path, "faiss.index"))
        embeddings = np.load(os.path.join(path, "embeddings.npy"))

        # Reconstruct units (no embeddings needed in EvidenceUnit objects after index load)
        units = [EvidenceUnit(**{**d, "embedding": None}) for d in unit_dicts]
        obj = object.__new__(cls)
        obj.config = config
        obj.units = units
        obj.id_to_unit = {u.unit_id: u for u in units}
        obj._unit_ids = [u.unit_id for u in units]
        obj._bm25_retriever = bm25
        obj._faiss_index = faiss_index
        obj._embeddings = embeddings
        logger.info("Index loaded from %s (%d units)", path, len(units))
        return obj

    # ─────────────────────────────────────────────────────────────────────────
    # Private
    # ─────────────────────────────────────────────────────────────────────────

    def _build_bm25(self, units: list[EvidenceUnit]):
        """Build bm25s index."""
        try:
            import bm25s
        except ImportError:
            raise ImportError("pip install bm25s")
        corpus = [u.text for u in units]
        retriever = bm25s.BM25()
        tokenised = bm25s.tokenize(corpus)
        retriever.index(tokenised)
        return retriever

    def _bm25_search(self, query: str, top_n: int) -> dict[str, float]:
        import bm25s
        q_tokens = bm25s.tokenize([query])
        results, scores = self._bm25_retriever.retrieve(q_tokens, k=min(top_n, len(self.units)))
        # results[0] = indices, scores[0] = scores
        out: dict[str, float] = {}
        for idx, score in zip(results[0], scores[0]):
            if score > 0:
                uid = self._unit_ids[int(idx)]
                # normalise BM25 scores to [0, 1]
                out[uid] = float(score)
        # min-max normalise
        if out:
            max_s = max(out.values())
            if max_s > 0:
                out = {k: v / max_s for k, v in out.items()}
        return out

    def _build_faiss(self, units: list[EvidenceUnit]) -> tuple:
        import faiss
        embeddings = np.array([u.embedding for u in units], dtype=np.float32)
        # L2-normalise → cosine similarity via inner product
        faiss.normalize_L2(embeddings)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        return index, embeddings

    def _dense_search(
        self,
        query_embedding: Optional[np.ndarray],
        top_n: int,
    ) -> dict[str, float]:
        if query_embedding is None:
            return {}
        import faiss
        q = query_embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(q)
        scores, indices = self._faiss_index.search(q, min(top_n, len(self.units)))
        out: dict[str, float] = {}
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                uid = self._unit_ids[int(idx)]
                # cosine scores are in [-1, 1]; shift to [0, 1]
                out[uid] = (float(score) + 1.0) / 2.0
        return out


def embed_units(
    units: list[EvidenceUnit],
    config: Config,
) -> list[EvidenceUnit]:
    """
    Fill unit.embedding for all units using sentence-transformers.
    Returns the same list (mutated in place for memory efficiency).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError("pip install sentence-transformers")

    logger.info("Encoding %d units with %s …", len(units), config.embedding_model)
    model = SentenceTransformer(config.embedding_model, device=config.embedding_device)
    texts = [u.text for u in units]
    batch = config.embedding_batch_size
    all_embs = []
    for i in range(0, len(texts), batch):
        embs = model.encode(texts[i:i + batch], show_progress_bar=False, normalize_embeddings=False)
        all_embs.append(embs)
    embeddings = np.concatenate(all_embs, axis=0)

    for unit, emb in zip(units, embeddings):
        unit.embedding = emb.tolist()

    logger.info("Embeddings shape: %s", embeddings.shape)
    return units


def embed_query(query: str, config: Config) -> np.ndarray:
    """Embed a single query string. Returns (D,) float32 array."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(config.embedding_model, device=config.embedding_device)
    return model.encode([query], normalize_embeddings=False)[0].astype(np.float32)
