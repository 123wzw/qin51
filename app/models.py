from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class CompanyNode(BaseModel):
    id: str
    name: str
    industry: str
    scale: float
    financial_health: float = Field(ge=0.0, le=1.0)
    risk_score: float = Field(ge=0.0, le=1.0)
    location: Optional[str] = None
    degree: Optional[int] = None
    centrality: Optional[float] = None


class SupplyEdge(BaseModel):
    source: str
    target: str
    weight: float = Field(ge=0.0, le=1.0)
    reliability: float = Field(ge=0.0, le=1.0)
    product_type: Optional[str] = None
    volume: Optional[float] = None
    contract_duration: Optional[int] = None


class GraphData(BaseModel):
    nodes: List[CompanyNode]
    edges: List[SupplyEdge]
    total_nodes: int
    total_edges: int


class CompanyDetail(BaseModel):
    node: CompanyNode
    suppliers: List[CompanyNode]
    customers: List[CompanyNode]
    in_degree: int
    out_degree: int


class RiskSource(BaseModel):
    node_id: str
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)


class RiskSimulationRequest(BaseModel):
    risk_source: RiskSource
    risk_type: str = "bankruptcy"
    max_depth: int = Field(default=3, ge=1, le=10)


class PropagationPath(BaseModel):
    path: List[str]
    path_risk: float
    end_risk: float


class RiskSimulationResponse(BaseModel):
    risk_source: RiskSource
    risk_type: str
    risk_scores: Dict[str, float]
    high_risk_nodes: List[Dict[str, Any]]
    propagation_paths: List[PropagationPath]
    max_risk: float
    total_affected_nodes: int


class StressTestRequest(BaseModel):
    risk_sources: List[RiskSource]
    risk_type: str = "industry_crisis"
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)


class RiskDistribution(BaseModel):
    high: int
    medium: int
    low: int
    none: int


class StressTestResponse(BaseModel):
    risk_sources: List[RiskSource]
    risk_type: str
    risk_scores: Dict[str, float]
    high_risk_nodes: List[Dict[str, Any]]
    risk_distribution: RiskDistribution
    max_risk: float
    average_risk: float
    affected_ratio: float
    total_nodes: int
    propagation_steps: List[Any] = Field(default_factory=list)
    meta: Optional[Dict[str, Any]] = None


class IndustryStressTestRequest(BaseModel):
    industry: str
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)
    risk_type: str = "industry_disruption"


class NodeMetrics(BaseModel):
    node_id: str
    in_degree: int
    out_degree: int
    total_degree: int
    betweenness_centrality: Optional[float] = None
    pagerank: Optional[float] = None


class HealthCheckResponse(BaseModel):
    status: str
    app_name: str
    version: str
    neo4j_connected: bool
    gnn_model_loaded: bool


class TimeSeriesSimRequest(BaseModel):
    risk_sources: List[RiskSource]
    risk_type: str = "bankruptcy"
    num_time_steps: int = Field(default=20, ge=1, le=100)
    inventory_decay_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    resistance_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    infection_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    seed: Optional[int] = None


class TimeStepSnapshotModel(BaseModel):
    time_step: int
    node_states: Dict[str, str]
    risk_scores: Dict[str, float]
    new_infections: List[str]
    new_resistances: List[str]
    new_recoveries: List[str]
    events: List[Dict[str, Any]]
    total_loss: float
    statistics: Dict[str, int]


class InfectionTimelineEntry(BaseModel):
    step: int
    infected: int
    resisting: int
    recovered: int


class TimeSeriesSimResponse(BaseModel):
    risk_sources: List[RiskSource]
    risk_type: str
    num_time_steps: int
    snapshots: List[TimeStepSnapshotModel]
    summary: Dict[str, Any]
    infection_timeline: List[InfectionTimelineEntry]


class InterventionRequest(BaseModel):
    risk_sources: List[RiskSource]
    risk_type: str = "bankruptcy"
    max_interventions: int = Field(default=5, ge=1, le=20)
    budget: float = Field(default=1.0, ge=0.0, le=10.0)


class InterventionActionModel(BaseModel):
    action_type: str
    target_id: str
    secondary_id: Optional[str] = None
    intensity: float
    estimated_impact: float


class InterventionResponse(BaseModel):
    interventions: List[InterventionActionModel]
    estimated_loss_reduction: float
    estimated_loss_without: float
    estimated_loss_with: float
    priority_order: List[int]
    reasoning: Dict[str, str]


class TimeSeriesWithInterventionRequest(BaseModel):
    risk_sources: List[RiskSource]
    risk_type: str = "bankruptcy"
    num_time_steps: int = Field(default=20, ge=1, le=100)
    max_interventions: int = Field(default=5, ge=1, le=20)
    budget: float = Field(default=1.0, ge=0.0, le=10.0)
    seed: Optional[int] = None
