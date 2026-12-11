"""
Coordinator REST API — v1 endpoints.

POST /api/v1/query  — Route query via TASR, synthesize answer, and update trust scores
GET  /api/v1/nodes  — List connected nodes with dynamic TASR trust weights
GET  /api/v1/health — Coordinator health status
"""
import inspect
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional
import json

import numpy as np

from fastapi import APIRouter, HTTPException, status

from coordinator.app.api.deps import get_flower_server
from coordinator.app.synthesis.ollama_client import OllamaSynthesizer
from coordinator.app.tasr.feedback import TASRFeedbackEngine
from coordinator.app.tasr.router import TrustAwareRouter
from shared.embeddings.local import LocalSentenceTransformerEmbeddings
from shared.schemas.common import (
    AttestationRequest,
    AttestationResponse,
    HealthResponse,
    NodeInfo,
    NodeListResponse,
    NodeStatus,
    QueryRequest,
    QueryResponse,
    RoutingInfo,
    RoutingStrategy,
    SourceResult,
)
import asyncio
from coordinator.app.rerank import Reranker, build_reranker
from coordinator.app.verify import (
    Candidate,
    Cascade,
    CascadeContext,
    CascadeResult,
    NodeStatsStore,
    Verdict,
    VerifierMetrics,
    build_cascade,
    rank_candidates,
)
from shared.config import JudgeConfig, load_judge_config



logger = logging.getLogger("coordinator.api")
router = APIRouter()

# Tolerated mean cosine between a node's claimed evidence embeddings and the
# coordinator's recomputation from the same returned text. Below this, the node
# sent embeddings that do not describe the evidence it returned.
EMBEDDING_MATCH_TOLERANCE = 0.99

synthesizer = OllamaSynthesizer()
embedder = LocalSentenceTransformerEmbeddings()

# Default router. The coordinator entry point rebuilds this from the `tasr:`
# block in config.yaml (optionally overridden by the K_ROUTE environment
# variable) via configure_tasr() before the API starts serving.
tasr_router = TrustAwareRouter()

def configure_tasr(tasr_config: Optional[Mapping[str, Any]] = None) -> TrustAwareRouter:
    """Build the TASR router from the coordinator's ``tasr:`` config block.

    Called by the coordinator entry point before the API starts serving, so the
    hyperparameters in ``coordinator/config.yaml`` actually take effect instead
    of silently falling back to the class defaults. Keys that are absent,
    ``None``, or not accepted by ``TrustAwareRouter`` are ignored so the
    router's own defaults apply.

    The routing fan-out ``k_route`` can be pinned through the ``K_ROUTE``
    environment variable. When it is set, it overrides the value in
    ``config.yaml`` so operators can experiment with routing width without
    editing the file and without restarting into a broken state from a typo.
    """
    global tasr_router

    accepted = set(inspect.signature(TrustAwareRouter.__init__).parameters) - {"self"}

    # Environment-variable pin for k_route, so operators can change routing
    # fan-out without editing config.yaml. Validation is strict and early so a
    # bad env value fails fast at startup rather than being discovered on the
    # first routed query.
    k_route_env = os.getenv("K_ROUTE")
    if k_route_env is not None:
        try:
            params_k_route = int(k_route_env)
        except ValueError as exc:
            raise RuntimeError(
                f"K_ROUTE must be a positive integer, got {k_route_env!r}"
            ) from exc
        if params_k_route < 1:
            raise RuntimeError(
                f"K_ROUTE must be a positive integer, got {params_k_route}"
            )
    else:
        params_k_route = None

    params: Dict[str, Any] = {
        key: value
        for key, value in (tasr_config or {}).items()
        if key in accepted and value is not None
    }
    # Env > config.yaml > router default.
    if params_k_route is not None:
        params["k_route"] = params_k_route

    tasr_router = TrustAwareRouter(**params)
    logger.info(
        "TASR router configured from coordinator config (%d param(s) applied): %s",
        len(params),
        params,
    )
    return tasr_router

# Default judge configuration (all new features OFF — Ground Rule 2).
judge_config: JudgeConfig = JudgeConfig()
reranker: Optional[Reranker] = None
verifier_cascade: Optional[Cascade] = None
verifier_node_stats: Optional[NodeStatsStore] = None
verifier_metrics = VerifierMetrics()


def configure_judge(config: Optional[JudgeConfig] = None) -> JudgeConfig:
    """Load judge configuration and initialize enabled components.

    When ``config`` is None, loads from ``JUDGE_CONFIG`` / default
    ``coordinator/judge_config.yaml`` (falling back to all-OFF defaults if
    the file is absent).
    """
    global judge_config, reranker, verifier_cascade, verifier_node_stats

    judge_config = config if config is not None else load_judge_config()
    reranker = build_reranker(judge_config)
    verifier_cascade = build_cascade(judge_config)
    verifier_node_stats = (
        NodeStatsStore(persist_path=judge_config.verifier.node_stats_path)
        if judge_config.verifier.enabled
        else None
    )
    logger.info(
        "Judge configured (rerank=%s, verifier=%s, ranking=%s)",
        judge_config.rerank.enabled,
        judge_config.verifier.enabled,
        judge_config.ranking.mode,
    )
    return judge_config

def _embedding_mismatch(claimed: Any, recomputed: Any) -> Optional[float]:
    """Mean cosine between a node's claimed evidence embeddings and the
    coordinator's recomputation from the same text, or None when not comparable."""
    if not claimed or not recomputed or len(claimed) != len(recomputed):
        return None
    a = np.asarray(claimed, dtype=np.float64)
    b = np.asarray(recomputed, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape:
        return None
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    valid = denom > 1e-12
    if not np.any(valid):
        return None
    return float(np.mean((a[valid] * b[valid]).sum(axis=1) / denom[valid]))

@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest) -> QueryResponse:
    global reranker, verifier_cascade, verifier_node_stats
    flower = get_flower_server()

    # 1. Register newly detected nodes into TASR state
    for cid, info in flower.get_node_registry().items():
        nid = info.get("node_id", cid)
        if not info.get("authorized", True):
            continue
        if nid not in tasr_router.centroids:
            centroid = info.get("centroid")
            profile_centroids = info.get("profile_centroids")
            doc_embeddings = info.get("doc_embeddings")

            if centroid is None:
                logger.warning(
                    "Node '%s' registered without a centroid (profile_error=%s) — "
                    "it cannot be ranked by similarity until it reports one",
                    nid,
                    info.get("profile_error"),
                )

            fp = info.get("hardware_fingerprint") or flower.admission_manager.get_fingerprint_for_node(nid)
            initial_trust_state = (
                flower.admission_manager.get_fingerprint_trust_state(fp) if fp else None
            )

            tasr_router.register_client(
                client_id=nid,
                centroid=centroid if centroid is not None else [0.0] * embedder.dimension,
                doc_embeddings=doc_embeddings,
                profile_centroids=profile_centroids,
                initial_trust_state=initial_trust_state,
            )

    # 2. Compute query embedding & obtain primary and feedback node targets
    q_emb = await asyncio.to_thread(embedder.embed_query, req.query)
    primary_routed, feedback_targets = tasr_router.route_query(q_emb)

    # 3. Dispatch to all feedback targets (Primary + Scheduled Exploration)
    try:
        result = await asyncio.to_thread(
            flower.broker.submit_query,
            query=req.query,
            top_k=req.top_k,
            filters=dict(req.filters) if req.filters else {},
            target_nodes=feedback_targets,
            timeout=120.0,
        )
    except TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(exc))
    except Exception as exc:
        logger.error("Query dispatch failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc))

    if "error" in result and not result.get("nodes"):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=result["error"],
        )

    node_results: Dict[str, Any] = result.get("nodes", {})

    # 4a. Compute coordinator-side recomputed embeddings once and share between
    #     the verifier cascade (Integrity/Outlier) and TASR feedback (Step 5).
    verified_embeddings: Dict[str, List[List[float]]] = {}
    chunk_recomputed_embeddings: Dict[tuple[str, int], List[float]] = {}

    nodes_to_embed = list(feedback_targets)
    if judge_config.verifier.enabled:
        for nid in node_results:
            if nid not in nodes_to_embed:
                nodes_to_embed.append(nid)

    for nid in nodes_to_embed:
        results = (node_results.get(nid) or {}).get("results", []) or []
        non_empty_pairs = [
            (chunk_idx, str(chunk.get("content", "")).strip())
            for chunk_idx, chunk in enumerate(results)
            if str(chunk.get("content", "")).strip()
        ]
        if non_empty_pairs:
            contents = [text for _, text in non_empty_pairs]
            raw_vecs = await asyncio.to_thread(embedder.embed_documents, contents)
            vecs = [list(map(float, vec)) for vec in raw_vecs]
            verified_embeddings[nid] = vecs
            for (chunk_idx, _), vec in zip(non_empty_pairs, vecs):
                chunk_recomputed_embeddings[(str(nid), chunk_idx)] = vec
        else:
            verified_embeddings[nid] = []

    # 4b. Build merged candidates, optionally rerank, optionally verify, then rank & synthesize
    node_doc_embeddings: Dict[str, List[List[float]]] = {}
    candidates: List[Candidate] = []

    for node_id, node_data in node_results.items():
        doc_embeddings = node_data.get("doc_embeddings", [])
        node_doc_embeddings[node_id] = doc_embeddings
        current_trust = float(tasr_router.compute_trust_weight(node_id))

        for chunk_idx, chunk in enumerate(node_data.get("results", [])):
            returned_emb = (
                doc_embeddings[chunk_idx]
                if chunk_idx < len(doc_embeddings)
                else None
            )
            candidates.append(
                Candidate(
                    idx=len(candidates),
                    text=str(chunk.get("content", "")),
                    node_id=str(node_id),
                    node_trust=current_trust,
                    retrieval_score=float(chunk.get("score") or 0.0),
                    returned_embedding=returned_emb,
                    recomputed_embedding=chunk_recomputed_embeddings.get(
                        (str(node_id), chunk_idx)
                    ),
                    metadata=dict(chunk.get("metadata") or {}),
                )
            )

    # Optional cross-encoder reranking (never blocks the FastAPI event loop)
    rerank_succeeded = False
    if judge_config.rerank.enabled and candidates:
        if reranker is None:
            reranker = build_reranker(judge_config)
        active_reranker = reranker

        if active_reranker is not None:
            # Cap before scoring: keep highest retrieval-score candidates
            max_cands = judge_config.rerank.max_candidates
            if len(candidates) > max_cands:
                candidates.sort(key=lambda c: c.retrieval_score, reverse=True)
                candidates = candidates[:max_cands]

            passages = [c.text for c in candidates]
            try:
                scores = await asyncio.wait_for(
                    asyncio.to_thread(active_reranker.score, req.query, passages),
                    timeout=judge_config.rerank.timeout_s,
                )
                for cand, rr_score in zip(candidates, scores):
                    cand.rerank_score = (
                        float(rr_score) if rr_score is not None else None
                    )
                rerank_succeeded = True
            except Exception as exc:
                logger.warning(
                    "Reranker failed or timed out (fail_open=%s): %s",
                    judge_config.verifier.fail_open,
                    exc,
                )
                for cand in candidates:
                    cand.rerank_score = None
                if not judge_config.verifier.fail_open:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=f"Reranker failed: {exc}",
                    ) from exc

    # Optional cascaded verification (Stages 0-2; Stage 3 NLI added in Task 6)
    cascade_result: Optional[CascadeResult] = None
    if judge_config.verifier.enabled:
        if verifier_cascade is None:
            verifier_cascade = build_cascade(judge_config)
        if verifier_node_stats is None:
            verifier_node_stats = NodeStatsStore(
                persist_path=judge_config.verifier.node_stats_path
            )
        active_cascade = verifier_cascade

        if active_cascade is not None:
            node_centroids: Dict[str, Any] = {}
            node_trust_map: Dict[str, float] = {}
            for nid in node_results:
                node_trust_map[nid] = float(tasr_router.compute_trust_weight(nid))
                profile = tasr_router.profile_centroids.get(nid)
                if profile is not None and len(profile) > 0:
                    node_centroids[nid] = profile
                elif nid in tasr_router.centroids:
                    node_centroids[nid] = tasr_router.centroids[nid]

            cascade_ctx = CascadeContext(
                config=judge_config.verifier,
                node_stats=verifier_node_stats,
                all_candidates=candidates,
                node_trust=node_trust_map,
                node_centroids=node_centroids,
                embedding_dim=getattr(embedder, "dimension", None),
            )
            try:
                cascade_result = await active_cascade.arun(
                    req.query, candidates, cascade_ctx
                )
            except Exception as exc:
                logger.warning(
                    "Verifier cascade failed (fail_open=%s): %s",
                    judge_config.verifier.fail_open,
                    exc,
                )
                cascade_result = None
                if not judge_config.verifier.fail_open:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=f"Verifier failed: {exc}",
                    ) from exc

    ranking_out = rank_candidates(
        candidates=candidates,
        cascade_result=cascade_result,
        ranking_mode=judge_config.ranking.mode,
    )
    if cascade_result is not None:
        verifier_log_payload = verifier_metrics.record(
            candidates,
            cascade_result,
            all_rejected=ranking_out.all_rejected,
        )
        logger.info(
            "verifier_query_summary %s",
            json.dumps(verifier_log_payload, sort_keys=True),
        )

    all_sources: List[SourceResult] = []
    generation_sources: List[SourceResult] = []
    rejected_count = ranking_out.rejected_count

    for item in ranking_out.ranked:
        cand = item.candidate
        vres = item.stage_result

        src = SourceResult(
            content=cand.text,
            score=cand.retrieval_score,
            metadata=cand.metadata,
            node_id=cand.node_id,
            trust_score=cand.node_trust,
            rank_score=item.rank_score,
            rerank_score=cand.rerank_score if rerank_succeeded else None,
            verdict=vres.verdict.value if vres is not None else None,
            verifier_confidence=vres.confidence if vres is not None else None,
            stage_exited=vres.stage if vres is not None else None,
        )
        all_sources.append(src)
        if cand.node_id in primary_routed:
            generation_sources.append(src)

    if req.use_llm and not ranking_out.all_rejected:
        answer = await asyncio.to_thread(
            synthesizer.synthesize, query=req.query, sources=generation_sources
        )
    else:
        answer = None
        if ranking_out.all_rejected:
            logger.warning(
                "LLM synthesis skipped: all %d retrieved candidates were rejected by verifier",
                rejected_count,
            )
        else:
            logger.info("LLM synthesis skipped for query (use_llm=false)")

    # 5. Compute TASR feedback signals across all feedback targets (reusing verified_embeddings).
    for nid in feedback_targets:
        mismatch = _embedding_mismatch(
            node_doc_embeddings.get(nid, []), verified_embeddings.get(nid, [])
        )
        if mismatch is not None and mismatch < EMBEDDING_MATCH_TOLERANCE:
            logger.warning(
                "Node '%s' returned evidence embeddings inconsistent with its returned "
                "text (mean cosine %.3f < %.2f) — trust scored from recomputed embeddings",
                nid,
                mismatch,
                EMBEDDING_MATCH_TOLERANCE,
            )

    f_rel: Dict[str, float] = {}
    f_cons: Dict[str, float] = {}
    node_trust_rel: Dict[str, float] = {}
    f_ver: Optional[Dict[str, float]] = None

    use_rerank_relevance = (
        judge_config.trust.rerank_as_relevance and rerank_succeeded
    )
    verifier_weight = float(judge_config.trust.verifier_weight)
    use_verifier_feedback = verifier_weight > 0.0 and cascade_result is not None
    if use_verifier_feedback:
        f_ver = {}

    for nid in feedback_targets:
        docs = verified_embeddings.get(nid, [])
        if use_rerank_relevance:
            node_rr_scores = [
                c.rerank_score
                for c in candidates
                if c.node_id == str(nid) and c.rerank_score is not None
            ]
            if node_rr_scores:
                f_rel[nid] = TASRFeedbackEngine.calculate_rerank_relevance(node_rr_scores)
            elif not docs:
                f_rel[nid] = 0.0
            else:
                f_rel[nid] = TASRFeedbackEngine.calculate_relevance(q_emb, docs)
        else:
            f_rel[nid] = TASRFeedbackEngine.calculate_relevance(q_emb, docs)

        centroids = tasr_router.profile_centroids.get(nid)
        f_cons[nid] = TASRFeedbackEngine.calculate_consistency(q_emb, centroids, docs)
        node_trust_rel[nid] = tasr_router.reputation.get(nid, 1.0)

        if use_verifier_feedback and f_ver is not None and cascade_result is not None:
            node_stage_results = [
                cascade_result.results[c.idx]
                for c in candidates
                if c.node_id == str(nid) and c.idx in cascade_result.results
            ]
            ver_signal = TASRFeedbackEngine.calculate_verifier_signal(node_stage_results)
            if ver_signal is not None:
                f_ver[nid] = ver_signal

    f_agr = TASRFeedbackEngine.calculate_cross_client_agreement(
        feedback_targets, verified_embeddings, f_rel, node_trust_rel
    )

    # 6. Apply median-thresholded trust updates and persist by hardware fingerprint.
    eligible_targets: Optional[set] = None
    if tasr_router.min_query_affinity > 0:
        affinities = tasr_router.query_affinity(q_emb)
        eligible_targets = {
            nid
            for nid in feedback_targets
            if affinities.get(nid, 0.0) >= tasr_router.min_query_affinity
        }

    tasr_router.update_trust(
        feedback_targets,
        f_rel,
        f_cons,
        f_agr,
        eligible=eligible_targets,
        f_ver=f_ver,
        verifier_weight=verifier_weight if use_verifier_feedback else 0.0,
    )
    for nid in feedback_targets:
        fp = flower.admission_manager.get_fingerprint_for_node(nid)
        if fp:
            trust_dict = tasr_router.export_trust_state(nid)
            flower.admission_manager.save_fingerprint_trust_state(fp, trust_dict)

    # 7. Build telemetry payload
    current_trust_map = {
        nid: float(tasr_router.compute_trust_weight(nid))
        for nid in tasr_router.trust_states
    }

    selected_nodes = list(node_results.keys())
    routing_strategy = RoutingStrategy.TASR if primary_routed else RoutingStrategy.BROADCAST

    verifier_telemetry: Optional[Dict[str, Any]] = None
    if cascade_result is not None:
        verifier_telemetry = {
            "stage_counts": dict(cascade_result.stage_counts),
            "timings_ms": dict(cascade_result.timings_ms),
            "rejected_count": rejected_count,
            "all_rejected": ranking_out.all_rejected,
        }

    routing_info = RoutingInfo(
        strategy_used=routing_strategy,
        selected_nodes=selected_nodes,
        trust_scores=current_trust_map,
        total_nodes_queried=len(selected_nodes),
        failed_nodes=[],
        verifier=verifier_telemetry,
    )

    return QueryResponse(
        answer=answer,
        sources=all_sources,
        routing_info=routing_info,
    )

@router.post("/nodes/attest", response_model=AttestationResponse)
def attest_node(req: AttestationRequest) -> AttestationResponse:
    """Pre-flight hardware attestation handshake."""
    flower = get_flower_server()
    admitted, msg, lease = flower.admission_manager.attest_and_admit(
        req, channel="rest-preflight"
    )
    if not admitted:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=msg,
        )
    return AttestationResponse(
        admitted=True,
        lease_token=lease,
        fingerprint=req.fingerprint,
        message=msg,
        max_nodes_per_host=flower.admission_manager.max_nodes_per_host,
    )


@router.get("/attestation/summary")
def get_attestation_summary() -> Dict[str, Any]:
    flower = get_flower_server()
    return flower.admission_manager.get_summary()


@router.get("/nodes", response_model=NodeListResponse)
def list_nodes() -> NodeListResponse:
    flower = get_flower_server()
    registry = flower.get_node_registry()

    nodes: List[NodeInfo] = []
    for cid, info in registry.items():
        nid = info.get("node_id", cid)
        status_str = info.get("status", "unknown")
        if status_str == "healthy":
            node_status = NodeStatus.HEALTHY
        elif status_str == "rejected_sybil":
            node_status = NodeStatus.REJECTED_SYBIL
        else:
            node_status = NodeStatus.DEGRADED

        current_trust = 1.0
        u_rel = 1.0
        u_cons = 1.0
        u_agr = 1.0
        s_i = 0.7
        feedback_count = 0

        if nid in tasr_router.trust_states:
            state = tasr_router.trust_states[nid]
            current_trust = float(tasr_router.compute_trust_weight(nid))
            u_rel = float(state.u_rel)
            u_cons = float(state.u_cons)
            u_agr = float(state.u_agr)
            s_i = float(state.s_i)
            feedback_count = int(state.feedback_count)

        fp = info.get("hardware_fingerprint") or flower.admission_manager.get_fingerprint_for_node(nid)
        is_auth = info.get("authorized", flower.admission_manager.is_authorized(nid))
        att_status = "verified" if is_auth else "rejected_sybil"

        nodes.append(
            NodeInfo(
                node_id=nid,
                address=cid,
                status=node_status,
                trust_score=current_trust,
                domain=info.get("domain", ""),
                u_rel=u_rel,
                u_cons=u_cons,
                u_agr=u_agr,
                s_i=s_i,
                feedback_count=feedback_count,
                hardware_fingerprint=fp,
                attestation_status=att_status,
                authorized=is_auth,
                last_seen=datetime.utcnow(),
            )
        )

    return NodeListResponse(nodes=nodes)


@router.get("/tasr/summary")
def get_tasr_summary() -> Dict[str, Any]:
    return {
        "defense_mode": tasr_router.defense_mode,
        "total_queries": tasr_router.query_count,
        "warmup_queries": tasr_router.warmup_queries,
        "is_warmup_active": tasr_router.query_count <= tasr_router.warmup_queries,
        "exploration_interval": tasr_router.explore_interval,
        "nodes": {
            str(nid): {
                "effective_trust": float(tasr_router.compute_trust_weight(nid)),
                "u_rel": float(tasr_router.reputation.get(nid, 1.0)),
                "u_cons": float(tasr_router.consistency_trust.get(nid, 1.0)),
                "u_agr": float(tasr_router.agreement_trust.get(nid, 1.0)),
                "s_i": float(tasr_router._cold_start_factor(nid)),
                "feedback_count": int(tasr_router.feedback_count.get(nid, 0)),
                "reputation_history": tasr_router.reputation_history.get(nid, []),
                "consistency_history": tasr_router.consistency_history.get(nid, []),
                "agreement_history": tasr_router.agreement_history.get(nid, []),
                "rel_feedback_history": tasr_router.rel_feedback_history.get(nid, []),
                "cons_feedback_history": tasr_router.cons_feedback_history.get(nid, []),
                "agr_feedback_history": tasr_router.agr_feedback_history.get(nid, []),
            }
            for nid in tasr_router.centroids
        },
    }

@router.get("/verifier/summary")
async def get_verifier_summary() -> Dict[str, Any]:
    """Returns per-node verdict counts, per-stage pass-through counts, and stage timing percentiles."""
    return verifier_metrics.summary(enabled=bool(judge_config.verifier.enabled))


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    flower = get_flower_server()
    registry = flower.get_node_registry()
    healthy = sum(1 for v in registry.values() if v.get("status") == "healthy")
    return HealthResponse(
        status="healthy",
        registered_nodes=len(registry),
        healthy_nodes=healthy,
    )
