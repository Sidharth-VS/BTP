from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, SerializerFunctionWrapHandler, model_serializer
from pydantic import (
    BaseModel,
    Field,
    GetJsonSchemaHandler,
    SerializerFunctionWrapHandler,
    model_serializer,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema

from shared.schemas.document import SearchResult

_OPTIONAL_SOURCE_JUDGE_FIELDS = (
    "rerank_score",
    "verdict",
    "verifier_confidence",
    "stage_exited",
)


class RoutingStrategy(str, Enum):
    BROADCAST = "broadcast"
    SINGLE_BEST = "single_best"
    TASR = "tasr"


class NodeStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    REJECTED_SYBIL = "rejected_sybil"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    top_k: int = Field(5, ge=1, le=100)
    routing_strategy: RoutingStrategy = RoutingStrategy.BROADCAST
    filters: Dict[str, Any] = Field(default_factory=dict)
    # When False, retrieval still runs but LLM synthesis is skipped and
    # `QueryResponse.answer` is returned as None.
    use_llm: bool = True


class SourceResult(SearchResult):
    node_id: str
    trust_score: float = Field(0.0, ge=0.0, le=1.0)
    # The TASR ranking key the coordinator orders evidence by: retrieval similarity
    # multiplied by the serving node's effective trust. `sources` is returned in
    # descending rank_score order, and the same order is used for LLM context.
    rank_score: float = Field(0.0, ge=0.0)
    # Optional judge telemetry fields; omitted from serialized output when None
    # so responses stay byte-identical when reranking/verification are disabled.
    rerank_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    verdict: Optional[str] = None
    verifier_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stage_exited: Optional[str] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> Dict[str, Any]:
        data: Dict[str, Any] = handler(self)
        for field_name in _OPTIONAL_SOURCE_JUDGE_FIELDS:
            if data.get(field_name) is None:
                data.pop(field_name, None)
        return data

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        if handler.mode == "serialization" and "serialization" in core_schema:
            core_schema = {k: v for k, v in core_schema.items() if k != "serialization"}
        return handler(core_schema)


class RoutingInfo(BaseModel):
    strategy_used: RoutingStrategy
    selected_nodes: List[str] = Field(default_factory=list)
    trust_scores: Dict[str, float] = Field(default_factory=dict)
    total_nodes_queried: int = 0
    failed_nodes: List[str] = Field(default_factory=list)
    # Optional verifier cascade summary (expected keys: stage_counts, timings_ms,
    # rejected_count); omitted from serialized output when verification is disabled.
    verifier: Optional[Dict[str, Any]] = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> Dict[str, Any]:
        data: Dict[str, Any] = handler(self)
        if data.get("verifier") is None:
            data.pop("verifier", None)
        return data

    @classmethod
    def __get_pydantic_json_schema__(
        cls, core_schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        if handler.mode == "serialization" and "serialization" in core_schema:
            core_schema = {k: v for k, v in core_schema.items() if k != "serialization"}
        return handler(core_schema)


class QueryResponse(BaseModel):
    answer: Optional[str] = None
    sources: List[SourceResult] = Field(default_factory=list)
    routing_info: RoutingInfo


class NodeInfo(BaseModel):
    node_id: str
    address: str
    status: NodeStatus = NodeStatus.HEALTHY
    trust_score: float = Field(1.0, ge=0.0, le=1.0)
    domain: str = ""
    capabilities: List[str] = Field(default_factory=list)
    last_seen: datetime = Field(default_factory=datetime.utcnow)
    u_rel: float = 1.0
    u_cons: float = 1.0
    u_agr: float = 1.0
    s_i: float = 0.7
    feedback_count: int = 0
    hardware_fingerprint: Optional[str] = None
    attestation_status: str = "verified"
    authorized: bool = True


class AttestationRequest(BaseModel):
    node_id: str
    fingerprint: str
    timestamp: float
    nonce: str
    hardware_summary: Dict[str, Any] = Field(default_factory=dict)
    signature: Optional[str] = None
    # Node-reported process start (epoch seconds); optional so older/hostile
    # nodes can attest without it. Unverified — used only for latency telemetry.
    node_started_at: Optional[float] = None


class AttestationResponse(BaseModel):
    admitted: bool
    lease_token: str
    fingerprint: str
    message: str
    max_nodes_per_host: int = 1


class NodeListResponse(BaseModel):
    nodes: List[NodeInfo] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str = "healthy"
    registered_nodes: int = 0
    healthy_nodes: int = 0