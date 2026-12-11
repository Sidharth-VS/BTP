# Project Memory & Handoff — Coordinator Judge, Verification Cascade & TASR Integration (Tasks 1–9)

**Branch:** `Sumit` (Tasks 1–6 merged to `origin/main` via PRs #27–#35; Tasks 7–9 committed and pushed on `Sumit` merged to `origin/main`)  
**Status:** Complete through Task 9 — ready for team lead configuration rollout and downstream evaluation  
**Verification Baseline:** `171 passed, 2 deselected` (fast offline suite) · `2 passed` (slow real-model suite) · Live 12-container Docker stack verified

---

## 1. Ground Rules & Invariants Maintained

* **All-OFF Defaults (Ground Rule 2):** Every judge feature defaults to OFF in both `shared/config.py` (`JudgeConfig()`) and `coordinator/judge_config.yaml`:
  * `rerank.enabled = false`
  * `verifier.enabled = false` (`nli.enabled = false`)
  * `ranking.mode = "legacy"`
  * `trust.rerank_as_relevance = false`, `trust.verifier_weight = 0.0`
  * With defaults active, `/api/v1/query` responses, TASR trust updates, and OpenAPI backward compatibility remain unchanged.
* **Strict Scope Boundary (Ground Rule 3):** Zero modifications were made in `nodes/`, `shared/flower/`, or `coordinator/app/flwr_server/`.
* **Offline Model Loading (Ground Rule 4):** Both cross-encoder models (`cross-encoder/ms-marco-MiniLM-L-6-v2` and `cross-encoder/nli-deberta-v3-base`) support `local_files_only=True` and lazy initialization so empty inputs and disabled configs never trigger downloads or weight loading.

---

## 2. Task-by-Task Work Completed (Tasks 1–9)

### Task 1 & Task 2 — Retrieval Evaluation Harness, Judge Config Schema & Scaffolding
* **Eval Harness (`tests/test_eval_retrieval.py`):** Added text normalization, retrieval metric calculations, mocked HTTP evaluation client tests, fixture validation, and CLI JSON export tests.
* **Configuration Schema (`shared/config.py`, `coordinator/judge_config.yaml`):**
  * Implemented typed config models (`JudgeConfig`, `RerankConfig`, `VerifierConfig`, `IntegrityStageConfig`, `OutlierStageConfig`, `RelevanceGateConfig`, `NLIStageConfig`, `RankingConfig`, `TrustConfig`) and `load_judge_config()` with `JUDGE_CONFIG_PATH` environment override and safe fallback to all-OFF defaults if the YAML is absent.
  * Added fail-fast validation for unknown keys, threshold ordering, and cross-field dependencies (`relevance_gate`, `ranking.mode="rerank"`, and `trust.rerank_as_relevance` require `rerank.enabled=True`; `trust.verifier_weight > 0` requires `verifier.enabled=True`).
* **Core Scaffolding (`coordinator/app/rerank/`, `coordinator/app/verify/`):**
  * Defined `Verdict` (`accept`, `reject`, `uncertain`), `Candidate`, `StageResult`, `CascadeContext`, `CascadeResult`, runtime-checkable `Stage` protocol, and factory helpers (`build_reranker`, `build_cascade`) returning `None` when disabled.
* **Tests:** `tests/test_eval_retrieval.py` (5), `coordinator/tests/test_judge_config.py` (11), `coordinator/tests/test_judge_scaffolding.py` (7).

### Task 3 — Cross-Encoder Reranker
* **Implementation (`coordinator/app/rerank/`):**
  * Built `CrossEncoderReranker` wrapping `cross-encoder/ms-marco-MiniLM-L-6-v2` with lazy loading, per-call passage deduplication, `sigmoid` and `minmax` normalization, input type validation, `max_candidates` cap, timeout handling, and `fail_open` fallback (`503` when `fail_open=False`).
  * Integrated lazy reranker caching into `coordinator/app/api/v1/endpoints.py` while keeping legacy output byte-identical when disabled.
* **Tests:** `coordinator/tests/test_reranker.py` (17 fast tests + 1 `@pytest.mark.slow` real MiniLM test).

### Task 4 — Backward-Compatible Response Schemas
* **Implementation (`coordinator/app/schemas/` & `coordinator/app/api/v1/endpoints.py`):**
  * Extended `SourceResult` with optional judge fields (`rerank_score`, `verdict`, `verifier_confidence`, `stage_exited`) and `RoutingInfo` with optional `verifier` telemetry.
  * Configured serialization to omit unset judge fields (preserving `answer: null` and emitting explicit `0.0` values) while exposing all properties in FastAPI's `/openapi.json`.
* **Tests:** `coordinator/tests/test_response_schema.py` (9 tests).

### Task 5 — Verifier Stages 0–2, Welford Node Stats & Cascade Runner
* **Implementation (`coordinator/app/verify/node_stats.py`, `stages.py`, `cascade.py`, `factory.py`):**
  * **Online Node Stats (`WelfordStats`, `NodeStatsStore`):** Numerically stable per-node running mean/variance of embedding distances with atomic JSON persistence.
  * **Stage 0 (`IntegrityStage`):** Rejects empty/whitespace or overlong text, missing/NaN/Inf/wrong-dimension/zero-norm embeddings, and returned-vs-recomputed embedding cosine mismatches below threshold.
  * **Stage 1 (`OutlierStage`):** Compares candidate embeddings against single or multi-centroid node profiles, enforces `min_samples` before rejecting, and flags borderline distances for downstream gating.
  * **Stage 2 (`RelevanceGateStage`):** Three-band verdict (`reject_below` / `accept_above`) on `rerank_score`, suppresses `ACCEPT` for outlier-flagged chunks, and no-ops when `rerank_score is None`.
  * **Cascade Runner (`Cascade`):** Short-circuits finalized `ACCEPT`/`REJECT` candidates, honors `fail_open` vs. `fail_closed`, and updates `NodeStatsStore` exclusively from accepted or unflagged-uncertain chunks (never poisoned/rejected/flagged chunks).
* **Tests:** `coordinator/tests/test_verifier_stages.py` (21 tests including spy short-circuit and malicious-node acceptance tests).

### Task 6 — NLI Model Wrapper & Stage 3 Contradiction/Entailment Check
* **Implementation (`coordinator/app/verify/nli.py`, `stages.py`, `cascade.py`, `types.py`, `factory.py`, `endpoints.py`):**
  * **`NLIModel`:** Thread-safe double-checked lazy loading of `cross-encoder/nli-deberta-v3-base`, dynamic `id2label` resolution (handles `int`/`str` keys and arbitrary casing, validates canonical `contradiction`/`entailment`/`neutral` labels), raw logits (`activation_fct=Identity()`, `apply_softmax=False`) + numerically stable softmax, and tokenizer-aware `truncate_text()`.
  * **`NLIStage`:** Selects top `rerank_score * node_trust` anchors from `ctx.accepted_candidates` (preferring distinct `node_id`s), skips same-node pairs, enforces `nli.max_pairs` in descending `rerank_score` order, gives `contradiction_reject` precedence over `entailment_accept`, and degrades cleanly to `UNCERTAIN` on timeout.
  * **Async Execution:** Added `Cascade.arun()` (awaiting `NLIStage.arun()` with `asyncio.wait_for(asyncio.to_thread(...))` and offloading sync stages via `asyncio.to_thread`) and wired `endpoints.py` to call `await active_cascade.arun(...)`.
  * **Merged to `main`:** PR #35 (`9981a7c`).
* **Tests:** `coordinator/tests/test_nli_stage.py` (11 fast unit/spy/endpoint tests + 1 `@pytest.mark.slow` real DeBERTa test). Verified offline loading (`local_files_only=True`).

### Task 7 — Ranking Integration
* **Implementation (`coordinator/app/verify/ranking.py`, `coordinator/app/verify/__init__.py`, `coordinator/app/api/v1/endpoints.py`):**
  * Extracted pure helper `rank_candidates()` returning `RankingResult(ranked, rejected_count, all_rejected, effective_mode)`.
  * Drops all `REJECT` candidates before ranking so rejected chunks never enter `sources` or LLM synthesis context.
  * Implements `ranking.mode`:
    * `legacy`: `max(retrieval_score * node_trust, 0.0)`
    * `rerank`: `max(rerank_score * node_trust * verifier_confidence, 0.0)` (defaults `verifier_confidence = 1.0` when verifier is disabled or failed open)
  * Prevents mixed score scales: if any surviving candidate has `rerank_score is None`, the entire query falls back to `legacy`.
  * **All-Rejected LLM Guard:** When at least one candidate was retrieved and all are rejected, skips `synthesizer.synthesize()`, returns `sources=[]`, `answer=None`, and emits `routing_info.verifier["all_rejected"] = True`. (Empty retrieval with 0 initial candidates keeps `all_rejected=False`.)
* **Commits (`Sumit`):** `97efff9`, `dda81f3`, `d51640d`.
* **Tests:** `coordinator/tests/test_ranking_integration.py` (8 unit & endpoint tests).

### Task 8 — TASR Feedback Integration
* **Implementation (`coordinator/app/tasr/feedback.py`, `coordinator/app/tasr/router.py`, `coordinator/app/api/v1/endpoints.py`):**
  * **`TASRFeedbackEngine.calculate_rerank_relevance()`:** Computes per-node mean `[0, 1]` rerank score matching cosine `calculate_relevance` aggregation; falls back cleanly to cosine relevance on reranker fail-open or missing scores.
  * **`TASRFeedbackEngine.calculate_verifier_signal()`:** Computes per-node verifier signal:
    $$f_{\text{ver}} = \text{accept\_rate}_{\text{conf}} - 1.0 \cdot \text{soft\_reject\_rate}_{\text{conf}} - 2.0 \cdot \text{integrity\_reject\_rate}_{\text{conf}}$$
  * **`TrustAwareRouter`:** Added `verifier_trust` (`u_ver` on `ClientTrustState`), verifier history tracking, multiplicative recovery/decay `_update_verifier_score()` scaled by `verifier_weight`, `_effective_trust()` multiplication (no-op at `1.0`), backward-compatible `export_trust_state()` (omits `u_ver` keys when unused), and optional `f_ver` / `verifier_weight` kwargs on `update_trust()`.
  * Honors existing `warmup_queries`, `defense_mode`, and `eligible` gates. Honest all-`ACCEPT` nodes never lose trust; hard `integrity`-rejected nodes lose trust strictly faster than soft-rejected nodes.
* **Commits (`Sumit`):** `48d45f4`, `e8a478d`, `a5c0713`.
* **Tests:** `coordinator/tests/test_tasr_judge_feedback.py` (7 tests) + all 18/18 unmodified `coordinator/tests/test_tasr_router.py` tests passing.

### Task 9 — Dashboard & Observability
* **Implementation (`coordinator/app/verify/metrics.py`, `coordinator/app/verify/__init__.py`, `coordinator/app/api/v1/endpoints.py`, `frontend/pages/1_Admin_Dashboard.py`):**
  * **`VerifierMetrics`:** Thread-safe collector tracking `queries_verified`, per-node `accept`/`reject`/`uncertain` counts, cumulative per-stage pass-through counts, and bounded sliding-window (`maxlen=200`) `p50`/`p95` stage timings in milliseconds (excluding 0-candidate short-circuited stages).
  * **Endpoint:** Added `GET /api/v1/verifier/summary` returning `enabled`, `queries_verified`, `per_node`, `per_stage_counts`, and `stage_timings_ms`.
  * **Structured Logging:** Emits a per-query JSON log line (`verifier_query_summary {...}`) on `coordinator.api` containing `stages_run`, `stage_counts`, `verdict_counts`, `rejected_count`, `all_rejected`, and `total_verifier_ms`.
  * **Admin Dashboard (`frontend/pages/1_Admin_Dashboard.py`):** Added `build_verifier_tables()`, `render_verifier_section()`, and a **✅ Verifier** tab rendering an explicit disabled notice when off/unavailable and 3 summary tables (per-node verdicts, stage pass-through counts, recent p50/p95 timings) when enabled.
* **Tests:** `coordinator/tests/test_verifier_observability.py` (6 tests including full in-process dashboard execution for disabled, unavailable, and enabled states).

---

## 3. End-to-End Query Pipeline (`/api/v1/query`)

1. **Routing & Retrieval:** Embeds query, selects nodes via `TrustAwareRouter.route_query()`, dispatches Flower query, recomputes text embeddings for verification.
2. **Reranking (optional):** When `rerank.enabled=True`, scores candidates via `CrossEncoderReranker` (respecting `max_candidates`, `timeout_s`, and `fail_open`).
3. **Verification Cascade (optional):** When `verifier.enabled=True`, runs `await active_cascade.arun()` across enabled stages (`integrity` → `outlier` → `relevance_gate` → `nli`) and commits clean baseline distances to `NodeStatsStore`.
4. **Ranking & Synthesis Guard:** Calls `rank_candidates()` to drop `REJECT` chunks and score survivors under `legacy` or `rerank` mode (falling back whole-query to `legacy` on partial rerank availability). Skips LLM synthesis if `all_rejected=True`.
5. **Observability:** Records cascade metrics in `VerifierMetrics` and emits structured `verifier_query_summary` JSON log line.
6. **TASR Trust Update:** Computes `f_rel` (cosine or `rerank_as_relevance`), `f_cons`, `f_agr`, and optional `f_ver`, updating `TrustAwareRouter` and persisting state by hardware fingerprint.

---

## 4. Verification Summary

| Suite / Check | Result | Notes |
| :--- | :--- | :--- |
| **Full Non-Slow Pytest Suite** | **171 passed**, 2 deselected, 0 skipped | `poetry run pytest coordinator/tests tests -q -m "not slow and not e2e"` |
| **Slow Real-Model Tests** | **2 passed** | Real `ms-marco-MiniLM-L-6-v2` + `nli-deberta-v3-base` (`-m slow`) |
| **Offline Local-Cache Check** | **Pass** | Both models loaded and passed score assertions with `local_files_only=True` |
| **Ground Rule 3 Scope Check** | **Pass** | Empty diff against `origin/main` for `nodes/`, `shared/flower/`, `coordinator/app/flwr_server/` |
| **Live Docker Compose Stack** | **Pass** | All 12 containers (`coordinator`, `frontend`, `node-1`–`node-10`) built & healthy; default-OFF `/api/v1/verifier/summary` (`enabled: false`), `/api/v1/query` (zero judge keys), and Streamlit **✅ Verifier** tab disabled banner verified in browser |

---

## 5. Handoff Notes for Team Lead (Enabling Judge Features in Docker / Experiments)

1. **Coordinator Image Dependencies:** `btp-coordinator` (`coordinator/Dockerfile` / `requirements.txt`) does **not** yet install `torch` or `sentence-transformers`. Install CPU-only `torch` and `sentence-transformers` in the coordinator image before enabling `rerank.enabled: true` or `verifier.nli.enabled: true` in Docker (otherwise both fail open to legacy behavior).
2. **Offline Model Cache Mount:** When running with `local_files_only: true` in Docker, mount or pre-bake the Hugging Face cache (`HF_HOME`) containing `cross-encoder/ms-marco-MiniLM-L-6-v2` and `cross-encoder/nli-deberta-v3-base` (and optionally set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
3. **Config Switching:** `coordinator/judge_config.yaml` is intentionally kept all-OFF on `Sumit`. Point `JUDGE_CONFIG_PATH` at an experiment YAML (or update `coordinator/judge_config.yaml`) to turn on reranking, verifier stages, `ranking.mode: rerank`, and TASR feedback.
4. **Known Edge Cases (Documented / Non-Blocking):**
   * *NLI Poisoned Anchors / Minority Views:* Documented in `NLIStage` docstring; mitigated by distinct-node anchor selection weighted by `rerank_score * node_trust`, cross-node-only pairing, and high `contradiction_reject` threshold.
   * *Exploration-Only Survivors:* `all_rejected` triggers strictly when all retrieved candidates are rejected (`sources == []`). If primary-routed chunks are all rejected while an exploration-only chunk survives, `all_rejected` is `False` even if `generation_sources` is empty.
   * *Cold-Start Docker Indexing:* All 10 nodes take ~6–7 minutes on a fresh container build to finish initial ChromaDB indexing and register over gRPC.