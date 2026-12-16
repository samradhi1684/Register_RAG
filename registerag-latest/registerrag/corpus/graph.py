"""
Evidence graph — connects EvidenceUnits via four edge types:

  entity     : two units share ≥1 named entity mention
  adjacency  : consecutive sentences in the same document
  semantic   : cosine similarity > threshold (FAISS NN)
  section    : two units share the same document + section_path

Stored as a sparse adjacency dict:
  {unit_id: [(neighbour_id, edge_type, weight), …]}

Construction is a one-time cost per corpus.
During inference, graph.neighbors(unit_id) returns immediate neighbours
used for 1-hop expansion.
"""
from __future__ import annotations
import logging
import os
import pickle
from collections import defaultdict
from typing import Optional

import numpy as np

from registerrag.config import Config
from registerrag.models import EvidenceUnit

logger = logging.getLogger(__name__)

Edge = tuple[str, str, float]   # (neighbour_id, edge_type, weight)


class EvidenceGraph:
    def __init__(self) -> None:
        self._adj: dict[str, list[Edge]] = defaultdict(list)

    # ─────────────────────────────────────────────────────────────────────────
    # Build
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def build(
        cls,
        units: list[EvidenceUnit],
        embeddings: Optional[np.ndarray],
        config: Config,
    ) -> "EvidenceGraph":
        g = cls()

        logger.info("Building adjacency + section edges…")
        g._add_adjacency_edges(units)

        logger.info("Building entity edges (inverted-index approach)…")
        g._add_entity_edges(units, config)

        if embeddings is not None:
            logger.info("Building semantic edges (FAISS NN)…")
            g._add_semantic_edges(units, embeddings, config)

        total_edges = sum(len(v) for v in g._adj.values())
        logger.info("Evidence graph: %d nodes, %d directed edges", len(units), total_edges)
        return g

    # ─────────────────────────────────────────────────────────────────────────
    # Query
    # ─────────────────────────────────────────────────────────────────────────

    def neighbors(self, unit_id: str) -> list[Edge]:
        """Return all direct neighbours of `unit_id`."""
        return self._adj.get(unit_id, [])

    def expand(
        self,
        seed_ids: list[str],
        hops: int = 1,
    ) -> set[str]:
        """
        BFS expansion from seed_ids.
        Returns the set of discovered neighbour IDs (excludes seeds).
        """
        visited = set(seed_ids)
        frontier = set(seed_ids)
        for _ in range(hops):
            next_frontier: set[str] = set()
            for uid in frontier:
                for nbr_id, _, _ in self.neighbors(uid):
                    if nbr_id not in visited:
                        next_frontier.add(nbr_id)
                        visited.add(nbr_id)
            frontier = next_frontier

        return visited - set(seed_ids)

    # ─────────────────────────────────────────────────────────────────────────
    # Persist
    # ─────────────────────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self._adj, f)
        logger.info("Graph saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "EvidenceGraph":
        g = cls()
        with open(path, "rb") as f:
            g._adj = pickle.load(f)
        logger.info("Graph loaded from %s", path)
        return g

    # ─────────────────────────────────────────────────────────────────────────
    # Private edge builders
    # ─────────────────────────────────────────────────────────────────────────

    def _add_edge(self, a: str, b: str, edge_type: str, weight: float) -> None:
        """Add directed edge a → b and b → a."""
        self._adj[a].append((b, edge_type, weight))
        self._adj[b].append((a, edge_type, weight))

    def _add_adjacency_edges(self, units: list[EvidenceUnit]) -> None:
        """Connect consecutive sentences in the same document."""
        by_doc: dict[str, list[EvidenceUnit]] = defaultdict(list)
        for u in units:
            by_doc[u.document_id].append(u)
        for doc_units in by_doc.values():
            sorted_units = sorted(doc_units, key=lambda u: u.sentence_idx)
            for i in range(len(sorted_units) - 1):
                self._add_edge(
                    sorted_units[i].unit_id,
                    sorted_units[i + 1].unit_id,
                    "adjacency",
                    1.0,
                )

    def _add_entity_edges(self, units: list[EvidenceUnit], config: Config) -> None:
        """
        Inverted index approach:
        - For each entity, collect units mentioning it
        - Cap at max_entity_units to avoid hub explosion
        - Connect entity_link_k nearest pairs
        """
        entity_index: dict[str, list[str]] = defaultdict(list)
        for u in units:
            for ent in u.entity_mentions:
                entity_index[ent].append(u.unit_id)

        seen_pairs: set[frozenset] = set()
        for ent, uid_list in entity_index.items():
            if len(uid_list) < 2:
                continue
            if len(uid_list) > config.graph_max_entity_units:
                uid_list = uid_list[: config.graph_max_entity_units]
            for i, a in enumerate(uid_list):
                for b in uid_list[i + 1 : i + 1 + config.graph_entity_link_k]:
                    pair = frozenset({a, b})
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        self._add_edge(a, b, "entity", 0.9)

    def _add_semantic_edges(
        self,
        units: list[EvidenceUnit],
        embeddings: np.ndarray,
        config: Config,
    ) -> None:
        """
        FAISS approximate NN for semantic edges.
        For each unit, find top-K neighbours by cosine similarity.
        Only add edge if similarity > threshold.
        """
        try:
            import faiss
        except ImportError:
            logger.warning("faiss not available; skipping semantic edges")
            return

        emb = embeddings.astype(np.float32).copy()
        faiss.normalize_L2(emb)
        dim = emb.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(emb)

        k = config.graph_semantic_top_k + 1   # +1 because self is always top match
        scores, indices = index.search(emb, k)
        unit_ids = [u.unit_id for u in units]

        seen_pairs: set[frozenset] = set()
        for i, (nbr_indices, nbr_scores) in enumerate(zip(indices, scores)):
            for j_idx, score in zip(nbr_indices, nbr_scores):
                if j_idx < 0 or j_idx == i:
                    continue
                cosine = (float(score) + 1.0) / 2.0  # shift from [-1,1] to [0,1]
                if cosine < config.graph_semantic_threshold:
                    continue
                pair = frozenset({unit_ids[i], unit_ids[j_idx]})
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    self._add_edge(unit_ids[i], unit_ids[j_idx], "semantic", cosine)
