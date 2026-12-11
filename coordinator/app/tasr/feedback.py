"""
TASR Feedback Engine matching base implementation (arXiv:2605.28112v2).
Calculates:
  1. Retrieval Relevance (f_rel)
  2. Profile Consistency (f_cons)
  3. Cross-Client Agreement (f_agr)
"""
from typing import Any, Dict, List, Optional, Union, Sequence
import numpy as np

class TASRFeedbackEngine:
    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            norm = np.linalg.norm(x)
            return x / (norm + 1e-8) if norm > 1e-12 else x
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        return np.where(norms > 1e-12, x / (norms + 1e-8), x)

    @classmethod
    def calculate_relevance(
        cls,
        query_embedding: Union[List[float], np.ndarray],
        doc_embeddings: Union[List[List[float]], np.ndarray],
        chunk_scores: Optional[List[float]] = None,
    ) -> float:
        """
        f_rel: Mean cosine similarity between query and returned evidence.
        Falls back to chunk_scores if doc_embeddings is empty.
        """
        if doc_embeddings is not None and len(doc_embeddings) > 0:
            q = cls._normalize(np.asarray(query_embedding, dtype=np.float64))
            docs = cls._normalize(np.asarray(doc_embeddings, dtype=np.float64))
            return float(np.mean(docs @ q))
        elif chunk_scores:
            return float(np.mean(chunk_scores))
        return 0.0

    @classmethod
    def calculate_consistency(
        cls,
        query_embedding: Union[List[float], np.ndarray],
        profile_centroids: Union[List[List[float]], np.ndarray],
        doc_embeddings: Union[List[List[float]], np.ndarray],
        rho: float = 0.6,
    ) -> float:
        """
        f_cons: Match between returned evidence and registered profile centroids.
        Matches exact formula from base/fedrag/rag/trust_defense.py.

        Returns 0.0 when there is no evidence (or no profile) to compare: an
        empty result set is a failure to substantiate the declared profile, not
        perfect consistency. The previous 1.0 default let a silent node sit at
        the trust ceiling forever.
        """
        if doc_embeddings is None or len(doc_embeddings) == 0:
            return 0.0
        if profile_centroids is None or len(profile_centroids) == 0:
            return 0.0

        q = cls._normalize(np.asarray(query_embedding, dtype=np.float64))
        docs = cls._normalize(np.asarray(doc_embeddings, dtype=np.float64))
        centroids = cls._normalize(np.asarray(profile_centroids, dtype=np.float64))

        if centroids.ndim == 1:
            centroids = centroids.reshape(1, -1)

        winner = int(np.argmax(centroids @ q))
        if centroids.shape[0] == 1:
            return float(np.mean(docs @ centroids[winner]))

        all_sims = centroids @ docs.T  # (K, M)
        weight = rho
        other_weight = (1.0 - weight) / (centroids.shape[0] - 1)
        weighted = weight * all_sims[winner]
        for idx in range(centroids.shape[0]):
            if idx != winner:
                weighted = weighted + other_weight * all_sims[idx]
        return float(np.mean(weighted))

    @classmethod
    def calculate_cross_client_agreement(
        cls,
        feedback_nodes: List[str],
        node_doc_embeddings: Dict[str, Union[List[List[float]], np.ndarray]],
        node_relevance_scores: Dict[str, float],
        node_trust_rel: Dict[str, float],
        rel_threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        f_agr: Relevance-trust-weighted peer agreement across qualified clients.
        Matches exact formula from base/fedrag/rag/trust_defense.py.

        Only nodes whose evidence cleared the relevance bar (B_q) can be
        compared with peers. Nodes outside B_q are scored 0.0: they produced no
        evidence the qualified peers could agree with, so treating them as a
        neutral 1.0 pinned their agreement trust at the ceiling (1.0 can never
        fall below a median of values <= 1.0).

        When fewer than two qualified, comparable peers exist the signal is
        uninformative; an empty dict is returned so the router skips the
        update instead of comparing a node against itself.
        """
        agreements: Dict[str, float] = {}
        if len(feedback_nodes) < 2:
            return agreements

        rel_scores = [node_relevance_scores.get(nid, 0.0) for nid in feedback_nodes]
        if rel_threshold is None:
            rel_threshold = float(np.median(rel_scores)) if rel_scores else 0.5

        relevant = [nid for nid in feedback_nodes if node_relevance_scores.get(nid, 0.0) >= rel_threshold]
        if len(relevant) < 2:
            return agreements

        doc_centroids: Dict[str, Optional[np.ndarray]] = {}
        for nid in relevant:
            docs = node_doc_embeddings.get(nid)
            if docs is not None and len(docs) > 0:
                docs_arr = cls._normalize(np.asarray(docs, dtype=np.float64))
                mean_vec = np.mean(docs_arr, axis=0)
                doc_centroids[nid] = cls._normalize(mean_vec)
            else:
                doc_centroids[nid] = None

        comparable = [nid for nid in relevant if doc_centroids.get(nid) is not None]
        if len(comparable) < 2:
            return agreements

        for nid in feedback_nodes:
            if nid not in comparable:
                agreements[nid] = 0.0
                continue

            weighted_sum = 0.0
            weight_total = 0.0
            for other in comparable:
                if other == nid:
                    continue
                peer_weight = node_trust_rel.get(other, 1.0)
                sim = float(np.dot(doc_centroids[nid], doc_centroids[other]))
                weighted_sum += peer_weight * sim
                weight_total += peer_weight

            agreements[nid] = float(weighted_sum / weight_total) if weight_total > 1e-12 else 1.0

        return agreements


    @classmethod
    def calculate_rerank_relevance(
        cls,
        rerank_scores: Sequence[Optional[float]],
    ) -> float:
        """
        f_rel (rerank mode): Mean cross-encoder rerank score per node.
        Preserves the mean aggregation and [0, 1] scale of calculate_relevance.
        Returns 0.0 when no finite rerank scores are available.
        """
        valid = [
            float(np.clip(score, 0.0, 1.0))
            for score in rerank_scores
            if score is not None and np.isfinite(score)
        ]
        if not valid:
            return 0.0
        return float(np.mean(valid))

    @classmethod
    def calculate_verifier_signal(
        cls,
        stage_results: Sequence[Any],
        *,
        soft_reject_penalty: float = 1.0,
        integrity_reject_penalty: float = 2.0,
    ) -> Optional[float]:
        """
        f_ver: Per-node verifier feedback signal for a single query.

        Computed as the confidence-weighted accept rate of the node's candidates
        minus rejection penalties, with hard ``integrity`` rejects penalized
        strictly more strongly than soft rejects (outlier, relevance_gate, nli):

            f_ver = accept_rate
                    - soft_reject_penalty * soft_reject_rate
                    - integrity_reject_penalty * integrity_reject_rate

        Returns:
            * Positive (> 0) for net accepts (all-ACCEPT yields +mean(confidence)).
            * 0.0 when all candidates are UNCERTAIN (neither accepted nor rejected).
            * Negative (< 0) for net rejects, with hard integrity rejects (~ -2.0)
              strictly worse than soft rejects (~ -1.0).
            * None when ``stage_results`` is empty (no candidates to score).
        """
        if not stage_results:
            return None

        total = len(stage_results)
        accept_sum = 0.0
        soft_reject_sum = 0.0
        integrity_reject_sum = 0.0

        for res in stage_results:
            verdict = getattr(res, "verdict", None)
            verdict_val = (
                verdict.value if hasattr(verdict, "value") else str(verdict).lower()
            )
            conf = float(np.clip(getattr(res, "confidence", 0.0), 0.0, 1.0))
            stage = str(getattr(res, "stage", "") or "").lower()

            if verdict_val == "accept":
                accept_sum += conf
            elif verdict_val == "reject":
                if stage == "integrity":
                    integrity_reject_sum += conf
                else:
                    soft_reject_sum += conf

        accept_rate = accept_sum / total
        soft_reject_rate = soft_reject_sum / total
        integrity_reject_rate = integrity_reject_sum / total

        return float(
            accept_rate
            - soft_reject_penalty * soft_reject_rate
            - integrity_reject_penalty * integrity_reject_rate
        )
