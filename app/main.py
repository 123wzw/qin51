import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .database import get_neo4j_manager
from .models import (
    GraphData,
    CompanyDetail,
    CompanyNode,
    NodeMetrics,
    RiskSimulationRequest,
    RiskSimulationResponse,
    StressTestRequest,
    StressTestResponse,
    IndustryStressTestRequest,
    HealthCheckResponse,
    TimeSeriesSimRequest,
    TimeSeriesSimResponse,
    TimeStepSnapshotModel,
    InfectionTimelineEntry,
    InterventionRequest,
    InterventionResponse,
    InterventionActionModel,
    TimeSeriesWithInterventionRequest,
)
from .graph_service import get_graph_service
from .risk_service import get_risk_service
from .stress_test_service import get_stress_test_service

logging.basicConfig(
    level=logging.INFO if not settings.debug else logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.app_name}...")

    try:
        risk_service = get_risk_service()
        if risk_service.model_loaded:
            logger.info("GNN model initialized successfully")
        else:
            logger.warning("GNN model failed to load, risk simulation will be unavailable")
    except Exception as e:
        logger.error(f"Error initializing GNN model: {e}")

    yield

    logger.info("Shutting down application...")
    try:
        neo4j = get_neo4j_manager()
        neo4j.close()
        logger.info("Neo4j connection closed")
    except Exception as e:
        logger.error(f"Error closing Neo4j connection: {e}")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="供应链风险图谱后端服务 - 基于 GNN 的风险传导预测",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthCheckResponse, tags=["系统"])
async def health_check():
    neo4j_connected = False
    try:
        neo4j = get_neo4j_manager()
        neo4j_connected = neo4j.verify_connectivity()
    except Exception:
        pass

    gnn_loaded = False
    try:
        risk_service = get_risk_service()
        gnn_loaded = risk_service.model_loaded
    except Exception:
        pass

    return HealthCheckResponse(
        status="healthy" if neo4j_connected or gnn_loaded else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        neo4j_connected=neo4j_connected,
        gnn_model_loaded=gnn_loaded,
    )


@app.get("/graph", response_model=GraphData, tags=["图数据"])
async def get_graph(
    limit: int = Query(default=100, ge=1, le=10000, description="返回节点数量上限"),
    industry: str = Query(default=None, description="按行业筛选"),
    min_risk: float = Query(default=None, ge=0.0, le=1.0, description="最低风险分数"),
):
    try:
        graph_service = get_graph_service()
        return graph_service.get_graph_data(
            limit=limit,
            industry=industry,
            min_risk=min_risk,
        )
    except Exception as e:
        logger.error(f"Error getting graph data: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch graph data: {str(e)}")


@app.get("/graph/node/{node_id}", response_model=CompanyDetail, tags=["图数据"])
async def get_node_detail(node_id: str):
    try:
        graph_service = get_graph_service()
        detail = graph_service.get_node_detail(node_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
        return detail
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting node detail: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch node detail: {str(e)}")


@app.get("/graph/node/{node_id}/neighbors", response_model=GraphData, tags=["图数据"])
async def get_node_neighbors(
    node_id: str,
    direction: str = Query(default="both", pattern="^(upstream|downstream|both)$"),
    depth: int = Query(default=1, ge=1, le=10),
):
    try:
        graph_service = get_graph_service()
        return graph_service.get_neighbors(
            node_id=node_id,
            direction=direction,
            depth=depth,
        )
    except Exception as e:
        logger.error(f"Error getting node neighbors: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch neighbors: {str(e)}")


@app.get("/graph/industries", response_model=list[str], tags=["图数据"])
async def get_industries():
    try:
        graph_service = get_graph_service()
        return graph_service.get_industries()
    except Exception as e:
        logger.error(f"Error getting industries: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch industries: {str(e)}")


@app.get("/graph/industry/{industry}", response_model=list[CompanyNode], tags=["图数据"])
async def get_nodes_by_industry(industry: str):
    try:
        graph_service = get_graph_service()
        return graph_service.get_nodes_by_industry(industry)
    except Exception as e:
        logger.error(f"Error getting nodes by industry: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch nodes: {str(e)}")


@app.get("/graph/node/{node_id}/metrics", response_model=NodeMetrics, tags=["图数据"])
async def get_node_metrics(node_id: str):
    try:
        graph_service = get_graph_service()
        metrics = graph_service.get_node_metrics(node_id)
        if metrics is None:
            raise HTTPException(status_code=404, detail=f"Node {node_id} not found")
        return metrics
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting node metrics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch metrics: {str(e)}")


@app.get("/graph/top-risk", response_model=list[CompanyNode], tags=["图数据"])
async def get_top_risk_nodes(limit: int = Query(default=20, ge=1, le=100)):
    try:
        graph_service = get_graph_service()
        return graph_service.get_top_risk_nodes(limit=limit)
    except Exception as e:
        logger.error(f"Error getting top risk nodes: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch top risk nodes: {str(e)}")


@app.post("/risk/simulate", response_model=RiskSimulationResponse, tags=["风险模拟"])
async def simulate_risk(request: RiskSimulationRequest):
    try:
        risk_service = get_risk_service()
        if not risk_service.model_loaded:
            raise HTTPException(status_code=503, detail="GNN model not available")
        return risk_service.simulate_risk(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error simulating risk: {e}")
        raise HTTPException(status_code=500, detail=f"Risk simulation failed: {str(e)}")


@app.get("/risk/types", tags=["风险模拟"])
async def get_risk_types():
    try:
        risk_service = get_risk_service()
        return risk_service.get_risk_types()
    except Exception as e:
        logger.error(f"Error getting risk types: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch risk types: {str(e)}")


@app.post("/stress-test/multi-source", response_model=StressTestResponse, tags=["压力测试"])
async def run_multi_source_stress_test(request: StressTestRequest):
    try:
        stress_service = get_stress_test_service()
        return stress_service.run_multi_source_stress_test(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error running stress test: {e}")
        raise HTTPException(status_code=500, detail=f"Stress test failed: {str(e)}")


@app.post("/stress-test/industry", response_model=StressTestResponse, tags=["压力测试"])
async def run_industry_stress_test(request: IndustryStressTestRequest):
    try:
        stress_service = get_stress_test_service()
        return stress_service.run_industry_stress_test(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error running industry stress test: {e}")
        raise HTTPException(status_code=500, detail=f"Industry stress test failed: {str(e)}")


@app.get("/stress-test/random", response_model=StressTestResponse, tags=["压力测试"])
async def run_random_stress_test(
    num_sources: int = Query(default=10, ge=1, le=100),
    intensity: float = Query(default=1.0, ge=0.0, le=1.0),
):
    try:
        stress_service = get_stress_test_service()
        return stress_service.run_random_stress_test(
            num_sources=num_sources,
            intensity=intensity,
        )
    except Exception as e:
        logger.error(f"Error running random stress test: {e}")
        raise HTTPException(status_code=500, detail=f"Random stress test failed: {str(e)}")


@app.get("/stress-test/industries", response_model=list[str], tags=["压力测试"])
async def get_stress_test_industries():
    try:
        stress_service = get_stress_test_service()
        return stress_service.get_industry_list()
    except Exception as e:
        logger.error(f"Error getting industries for stress test: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch industries: {str(e)}")


@app.get("/stress-test/cascade/{node_id}", tags=["压力测试"])
async def simulate_cascade_failure(
    node_id: str,
    threshold: float = Query(default=0.5, ge=0.0, le=1.0),
    max_rounds: int = Query(default=10, ge=1, le=20),
):
    try:
        stress_service = get_stress_test_service()
        return stress_service.simulate_cascade_failure(
            initial_failure_id=node_id,
            threshold=threshold,
            max_rounds=max_rounds,
        )
    except Exception as e:
        logger.error(f"Error simulating cascade failure: {e}")
        raise HTTPException(status_code=500, detail=f"Cascade simulation failed: {str(e)}")


@app.get("/system/sync-status", tags=["系统管理"])
async def get_graph_sync_status():
    try:
        risk_service = get_risk_service()
        return risk_service.get_sync_status()
    except Exception as e:
        logger.error(f"Error getting sync status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get sync status: {str(e)}")


@app.post("/system/trigger-sync", tags=["系统管理"])
async def trigger_graph_sync(force_full: bool = Query(default=False, description="Force full reload")):
    try:
        risk_service = get_risk_service()
        result = risk_service.trigger_sync(force_full=force_full)
        if not result.get("success"):
            raise HTTPException(status_code=500, detail=result.get("message", "Sync failed"))
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error triggering sync: {e}")
        raise HTTPException(status_code=500, detail=f"Sync trigger failed: {str(e)}")


@app.get("/system/inference-stats", tags=["系统管理"])
async def get_inference_performance_stats():
    try:
        risk_service = get_risk_service()
        return risk_service.get_inference_stats()
    except Exception as e:
        logger.error(f"Error getting inference stats: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get inference stats: {str(e)}")


def _build_sim_inputs(risk_service):
    inf = risk_service.inference
    if inf is None:
        raise RuntimeError("Inference engine not available")

    node_ids = list(risk_service._id_to_node_map.values())
    node_id_map = risk_service._node_id_map
    id_to_node_map = risk_service._id_to_node_map

    edge_list = []
    if hasattr(inf, 'edge_index'):
        import numpy as np
        ei = inf.edge_index
        if hasattr(ei, 'cpu'):
            ei = ei.cpu().numpy()
        ew = inf.edge_weight
        if ew is not None and hasattr(ew, 'cpu'):
            ew = ew.cpu().numpy()
        elif ew is None:
            import numpy as _np
            ew = _np.ones(ei.shape[1], dtype=np.float32)
        for i in range(ei.shape[1]):
            src_id = id_to_node_map.get(int(ei[0, i]), str(ei[0, i]))
            tgt_id = id_to_node_map.get(int(ei[1, i]), str(ei[1, i]))
            edge_list.append((src_id, tgt_id, float(ew[i]), 0.85))

    node_features = {}
    if hasattr(inf, 'x'):
        import numpy as np
        x = inf.x
        if hasattr(x, 'cpu'):
            x = x.cpu().numpy()
        for idx in range(x.shape[0]):
            nid = id_to_node_map.get(idx, str(idx))
            feat_vec = x[idx]
            node_features[nid] = {
                "financial_health": float(feat_vec[0]) if len(feat_vec) > 0 else 0.5,
                "scale": float(feat_vec[1]) if len(feat_vec) > 1 else 1.0,
                "inventory": float(feat_vec[2]) if len(feat_vec) > 2 else 0.5,
                "alternative_suppliers": float(feat_vec[3]) if len(feat_vec) > 3 else 0,
            }

    return node_ids, edge_list, node_features


@app.post("/simulation/time-series", response_model=TimeSeriesSimResponse, tags=["时序模拟"])
async def run_time_series_simulation(request: TimeSeriesSimRequest):
    try:
        risk_service = get_risk_service()
        if not risk_service.model_loaded:
            raise HTTPException(status_code=503, detail="GNN model not available")

        node_ids, edge_list, node_features = _build_sim_inputs(risk_service)

        source_indices = []
        source_intensities = []
        for src in request.risk_sources:
            idx = risk_service._get_node_index(src.node_id)
            if idx is not None:
                source_indices.append(idx)
                multipliers = {"bankruptcy": 1.0, "fire": 0.8, "trade_sanction": 0.9, "supply_disruption": 0.7}
                intensity = src.intensity * multipliers.get(request.risk_type, 1.0)
                source_intensities.append(intensity)

        if not source_indices:
            raise HTTPException(status_code=400, detail="No valid risk sources")

        def gnn_batch_fn(indices, intensities):
            try:
                result = risk_service.inference.predict(
                    source_indices=[int(i) for i in indices],
                    intensities=[float(x) for x in intensities],
                )
                scores = result["risk_scores"]
                if hasattr(scores, 'cpu'):
                    return scores.cpu().numpy()
                return scores
            except Exception:
                return None

        from .discrete_sim_engine import DiscreteEventSimulator

        initial_sources = []
        for src in request.risk_sources:
            initial_sources.append((src.node_id, src.intensity))

        simulator = DiscreteEventSimulator(
            node_ids=node_ids,
            edge_list=edge_list,
            node_features=node_features,
            gnn_predict_fn=gnn_batch_fn,
            num_time_steps=request.num_time_steps,
            inventory_decay_rate=request.inventory_decay_rate,
            resistance_threshold=request.resistance_threshold,
            infection_threshold=request.infection_threshold,
            seed=request.seed,
        )

        snapshots = simulator.run(initial_sources=initial_sources)
        summary = simulator.get_summary()

        snapshot_models = []
        for snap in snapshots:
            events_data = []
            for ev in snap.events:
                events_data.append({
                    "time_step": ev.time_step,
                    "event_type": ev.event_type,
                    "source_id": ev.source_id,
                    "target_id": ev.target_id,
                    "propagation_prob": ev.propagation_prob,
                    "actual_result": ev.actual_result,
                    "details": ev.details,
                })
            snapshot_models.append(TimeStepSnapshotModel(
                time_step=snap.time_step,
                node_states=snap.node_states,
                risk_scores=snap.risk_scores,
                new_infections=snap.new_infections,
                new_resistances=snap.new_resistances,
                new_recoveries=snap.new_recoveries,
                events=events_data,
                total_loss=snap.total_loss,
                statistics=snap.statistics,
            ))

        timeline = [
            InfectionTimelineEntry(
                step=entry["step"],
                infected=entry["infected"],
                resisting=entry["resisting"],
                recovered=entry["recovered"],
            )
            for entry in summary.get("infection_timeline", [])
        ]

        return TimeSeriesSimResponse(
            risk_sources=request.risk_sources,
            risk_type=request.risk_type,
            num_time_steps=request.num_time_steps,
            snapshots=snapshot_models,
            summary=summary,
            infection_timeline=timeline,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error running time series simulation: {e}")
        raise HTTPException(status_code=500, detail=f"Time series simulation failed: {str(e)}")


@app.post("/intervention/suggest", response_model=InterventionResponse, tags=["干预建议"])
async def suggest_interventions(request: InterventionRequest):
    try:
        risk_service = get_risk_service()
        if not risk_service.model_loaded:
            raise HTTPException(status_code=503, detail="GNN model not available")

        node_ids, edge_list, node_features = _build_sim_inputs(risk_service)

        source_indices = []
        source_intensities = []
        for src in request.risk_sources:
            idx = risk_service._get_node_index(src.node_id)
            if idx is not None:
                source_indices.append(idx)
                source_intensities.append(src.intensity)

        if not source_indices:
            raise HTTPException(status_code=400, detail="No valid risk sources")

        result = risk_service.inference.predict(
            source_indices=source_indices,
            intensities=source_intensities,
        )
        raw_scores = result["risk_scores"]
        if hasattr(raw_scores, 'cpu'):
            import numpy as np
            raw_scores = raw_scores.cpu().numpy()
        risk_scores = {}
        if isinstance(raw_scores, dict):
            risk_scores = {k: float(v) for k, v in raw_scores.items() if float(v) > 0.01}
        else:
            for i in range(len(raw_scores)):
                nid = risk_service._id_to_node_map.get(i, str(i))
                if float(raw_scores[i]) > 0.01:
                    risk_scores[nid] = float(raw_scores[i])

        from .intervention_service import InterventionAdvisor

        advisor = InterventionAdvisor(
            node_ids=node_ids,
            edge_list=edge_list,
            node_features=node_features,
            risk_scores=risk_scores,
        )

        intervention_result = advisor.suggest_interventions(
            max_interventions=request.max_interventions,
            budget=request.budget,
        )

        return InterventionResponse(
            interventions=[
                InterventionActionModel(
                    action_type=a.action_type,
                    target_id=a.target_id,
                    secondary_id=a.secondary_id,
                    intensity=round(a.intensity, 4),
                    estimated_impact=round(a.estimated_impact, 4),
                )
                for a in intervention_result.interventions
            ],
            estimated_loss_reduction=round(intervention_result.estimated_loss_reduction, 4),
            estimated_loss_without=round(intervention_result.estimated_loss_without, 4),
            estimated_loss_with=round(intervention_result.estimated_loss_with, 4),
            priority_order=intervention_result.priority_order,
            reasoning=intervention_result.reasoning,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error suggesting interventions: {e}")
        raise HTTPException(status_code=500, detail=f"Intervention suggestion failed: {str(e)}")


@app.post("/simulation/time-series-with-intervention", tags=["时序模拟"])
async def run_time_series_with_intervention(request: TimeSeriesWithInterventionRequest):
    try:
        risk_service = get_risk_service()
        if not risk_service.model_loaded:
            raise HTTPException(status_code=503, detail="GNN model not available")

        node_ids, edge_list, node_features = _build_sim_inputs(risk_service)

        source_indices = []
        for src in request.risk_sources:
            idx = risk_service._get_node_index(src.node_id)
            if idx is not None:
                source_indices.append(idx)

        if not source_indices:
            raise HTTPException(status_code=400, detail="No valid risk sources")

        result = risk_service.inference.predict(
            source_indices=source_indices,
            intensities=[src.intensity for src in request.risk_sources],
        )
        raw_scores = result["risk_scores"]
        if hasattr(raw_scores, 'cpu'):
            import numpy as np
            raw_scores = raw_scores.cpu().numpy()
        risk_scores = {}
        if isinstance(raw_scores, dict):
            risk_scores = {k: float(v) for k, v in raw_scores.items() if float(v) > 0.01}
        else:
            for i in range(len(raw_scores)):
                nid = risk_service._id_to_node_map.get(i, str(i))
                if float(raw_scores[i]) > 0.01:
                    risk_scores[nid] = float(raw_scores[i])

        from .intervention_service import InterventionAdvisor
        advisor = InterventionAdvisor(
            node_ids=node_ids,
            edge_list=edge_list,
            node_features=node_features,
            risk_scores=risk_scores,
        )
        intervention_result = advisor.suggest_interventions(
            max_interventions=request.max_interventions,
            budget=request.budget,
        )

        cut_edges = []
        strengthened_nodes = {}
        for a in intervention_result.interventions:
            if a.action_type == "cut_edge" and a.secondary_id:
                cut_edges.append((a.target_id, a.secondary_id))
            elif a.action_type == "strengthen_node":
                strengthened_nodes[a.target_id] = a.intensity

        def gnn_batch_fn(indices, intensities):
            try:
                result = risk_service.inference.predict(
                    source_indices=[int(i) for i in indices],
                    intensities=[float(x) for x in intensities],
                )
                scores = result["risk_scores"]
                if hasattr(scores, 'cpu'):
                    return scores.cpu().numpy()
                return scores
            except Exception:
                return None

        from .discrete_sim_engine import DiscreteEventSimulator

        initial_sources = [(src.node_id, src.intensity) for src in request.risk_sources]

        simulator_no_int = DiscreteEventSimulator(
            node_ids=node_ids,
            edge_list=edge_list,
            node_features=node_features,
            gnn_predict_fn=gnn_batch_fn,
            num_time_steps=request.num_time_steps,
            seed=request.seed,
        )
        snapshots_no_int = simulator_no_int.run(initial_sources=initial_sources)
        loss_no_int = snapshots_no_int[-1].total_loss if snapshots_no_int else 0

        simulator_with_int = DiscreteEventSimulator(
            node_ids=node_ids,
            edge_list=edge_list,
            node_features=node_features,
            gnn_predict_fn=gnn_batch_fn,
            num_time_steps=request.num_time_steps,
            seed=request.seed,
        )
        simulator_with_int.set_interventions(
            cut_edges=cut_edges,
            strengthened_nodes=strengthened_nodes,
        )
        snapshots_with_int = simulator_with_int.run(initial_sources=initial_sources)
        loss_with_int = snapshots_with_int[-1].total_loss if snapshots_with_int else 0

        snapshot_models = []
        for snap in snapshots_with_int:
            events_data = [
                {
                    "time_step": ev.time_step,
                    "event_type": ev.event_type,
                    "source_id": ev.source_id,
                    "target_id": ev.target_id,
                    "propagation_prob": ev.propagation_prob,
                    "actual_result": ev.actual_result,
                    "details": ev.details,
                }
                for ev in snap.events
            ]
            snapshot_models.append(TimeStepSnapshotModel(
                time_step=snap.time_step,
                node_states=snap.node_states,
                risk_scores=snap.risk_scores,
                new_infections=snap.new_infections,
                new_resistances=snap.new_resistances,
                new_recoveries=snap.new_recoveries,
                events=events_data,
                total_loss=snap.total_loss,
                statistics=snap.statistics,
            ))

        summary_with = simulator_with_int.get_summary()
        timeline = [
            InfectionTimelineEntry(
                step=entry["step"],
                infected=entry["infected"],
                resisting=entry["resisting"],
                recovered=entry["recovered"],
            )
            for entry in summary_with.get("infection_timeline", [])
        ]

        return {
            "risk_sources": [src.dict() for src in request.risk_sources],
            "risk_type": request.risk_type,
            "num_time_steps": request.num_time_steps,
            "snapshots": [s.dict() for s in snapshot_models],
            "summary": summary_with,
            "infection_timeline": [t.dict() for t in timeline],
            "intervention": {
                "interventions": [
                    {
                        "action_type": a.action_type,
                        "target_id": a.target_id,
                        "secondary_id": a.secondary_id,
                        "intensity": round(a.intensity, 4),
                        "estimated_impact": round(a.estimated_impact, 4),
                    }
                    for a in intervention_result.interventions
                ],
                "reasoning": intervention_result.reasoning,
            },
            "comparison": {
                "loss_without_intervention": round(loss_no_int, 4),
                "loss_with_intervention": round(loss_with_int, 4),
                "loss_reduction": round(loss_no_int - loss_with_int, 4),
                "loss_reduction_percent": round((loss_no_int - loss_with_int) / max(loss_no_int, 0.001) * 100, 2),
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error running time series with intervention: {e}")
        raise HTTPException(status_code=500, detail=f"Simulation with intervention failed: {str(e)}")
