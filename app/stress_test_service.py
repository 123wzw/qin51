import logging
import time
from typing import Dict, List, Optional, Any

import numpy as np

from .config import settings
from .models import (
    StressTestRequest,
    StressTestResponse,
    IndustryStressTestRequest,
    RiskDistribution,
    RiskSource,
)
from .risk_service import get_risk_service
from .memory_efficient_stress_test import (
    run_streaming_stress_test,
    run_cascade_simulation_memory_safe,
    MemoryMonitor,
)

logger = logging.getLogger(__name__)


class StressTestService:
    _instance: Optional["StressTestService"] = None

    def __new__(cls) -> "StressTestService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self) -> None:
        self.risk_service = get_risk_service()

    def _predict_batch_scores(
        self, source_indices: List[int], intensities: List[float]
    ) -> np.ndarray:
        inf = self.risk_service.inference
        if inf is None:
            raise RuntimeError("Inference engine not available")

        if hasattr(inf, "predict_batch"):
            return inf.predict_batch(source_indices, intensities)

        result = inf.predict(source_indices=source_indices, intensities=intensities)
        scores = result["risk_scores"]
        if isinstance(scores, dict):
            arr = np.zeros(self.risk_service._optimized_inference.num_nodes if self.risk_service._optimized_inference else len(scores), dtype=np.float32)
            for nid_str, score in scores.items():
                try:
                    idx = self.risk_service._node_id_map.get(str(nid_str))
                    if idx is not None and idx < len(arr):
                        arr[idx] = float(score)
                except Exception:
                    pass
            return arr
        return np.asarray(scores, dtype=np.float32)

    def run_multi_source_stress_test(
        self,
        request: StressTestRequest,
    ) -> StressTestResponse:
        if not self.risk_service.model_loaded or self.risk_service.inference is None:
            raise RuntimeError("GNN model not loaded")

        t0 = time.time()

        source_indices: List[int] = []
        source_intensities: List[float] = []

        for source in request.risk_sources:
            idx = self.risk_service._get_node_index(source.node_id)
            if idx is not None:
                source_indices.append(idx)
                source_intensities.append(float(source.intensity) * float(request.intensity))

        if len(source_indices) == 0:
            raise ValueError("No valid risk sources found")

        logger.info(
            f"Stress test starting: {len(source_indices)} sources, "
            f"intensity={request.intensity:.2f}, type={request.risk_type}"
        )

        num_nodes = (
            self.risk_service.inference.num_nodes
            if hasattr(self.risk_service.inference, "num_nodes")
            else len(self.risk_service._node_id_map)
        )

        mem = MemoryMonitor(
            enabled=settings.memory_monitor_enabled,
            log_interval_sec=3.0,
        )

        result = run_streaming_stress_test(
            source_indices=source_indices,
            source_intensities=source_intensities,
            predict_single_fn=self._predict_batch_scores,
            num_nodes=num_nodes,
            id_to_node_map=self.risk_service._id_to_node_map,
            max_parallel_sources=settings.max_parallel_sources_per_batch,
            max_total_sources=settings.max_stress_sources,
            memory_monitor=mem,
            progress_callback=lambda p, t: logger.debug(
                f"Stress test progress: {p}/{t}"
            ),
        )

        risk_dist = result.get("risk_distribution", {})
        distribution = RiskDistribution(
            high=int(risk_dist.get("high", 0)),
            medium=int(risk_dist.get("medium", 0)),
            low=int(risk_dist.get("low", 0)),
            none=int(risk_dist.get("none", num_nodes)),
        )

        total_nodes = num_nodes
        affected_count = distribution.high + distribution.medium + distribution.low
        affected_ratio = affected_count / total_nodes if total_nodes > 0 else 0.0

        elapsed = time.time() - t0
        logger.info(
            f"Stress test completed in {elapsed:.2f}s: "
            f"affected={affected_count}/{total_nodes} ({affected_ratio*100:.1f}%), "
            f"max_risk={result.get('max_risk', 0):.3f}"
        )

        result_meta: Dict[str, Any] = {
            "elapsed_seconds": round(elapsed, 2),
            "sources_processed": result.get("sources_processed", 0),
        }
        if "memory_profile" in result:
            result_meta["memory_profile"] = result["memory_profile"]

        return StressTestResponse(
            risk_sources=request.risk_sources,
            risk_type=request.risk_type,
            risk_scores=result.get("risk_scores", {}),
            high_risk_nodes=result.get("high_risk_nodes", []),
            risk_distribution=distribution,
            max_risk=result.get("max_risk", 0.0),
            average_risk=result.get("average_risk", 0.0),
            affected_ratio=affected_ratio,
            total_nodes=total_nodes,
            propagation_steps=[],
            meta=result_meta,
        )

    def run_industry_stress_test(
        self,
        request: IndustryStressTestRequest,
    ) -> StressTestResponse:
        if not self.risk_service.model_loaded or self.risk_service.inference is None:
            raise RuntimeError("GNN model not loaded")

        industry_nodes = self._get_industry_nodes(request.industry)

        if len(industry_nodes) == 0:
            raise ValueError(f"No nodes found for industry: {request.industry}")

        logger.info(
            f"Industry stress test: {request.industry}, "
            f"{len(industry_nodes)} nodes, intensity={request.intensity}"
        )

        risk_sources = [
            RiskSource(node_id=nid, intensity=request.intensity)
            for nid in industry_nodes
        ]

        stress_request = StressTestRequest(
            risk_sources=risk_sources,
            risk_type=request.risk_type,
            intensity=1.0,
        )

        return self.run_multi_source_stress_test(stress_request)

    def _get_industry_nodes(self, industry: str) -> List[str]:
        try:
            from .database import get_neo4j_manager
            neo4j = get_neo4j_manager()
            query = """
                MATCH (c:Company)
                WHERE c.industry = $industry
                RETURN id(c) AS node_id
            """
            result = neo4j.execute_read(query, {"industry": industry})
            return [str(r["node_id"]) for r in result]
        except Exception as e:
            logger.warning(f"Failed to get industry nodes from Neo4j: {e}")
            return []

    def run_random_stress_test(
        self,
        num_sources: int = 10,
        intensity: float = 1.0,
        risk_type: str = "random_disruption",
    ) -> StressTestResponse:
        if not self.risk_service.model_loaded or self.risk_service.inference is None:
            raise RuntimeError("GNN model not loaded")

        num_nodes = len(self.risk_service._id_to_node_map)
        num_sources = min(num_sources, num_nodes)

        rng = np.random.RandomState(int(time.time()) % (2**31))
        random_indices = rng.choice(num_nodes, size=num_sources, replace=False).tolist()

        risk_sources = []
        for idx in random_indices:
            node_id = self.risk_service._id_to_node_map.get(int(idx))
            if node_id:
                risk_sources.append(RiskSource(node_id=node_id, intensity=intensity))

        stress_request = StressTestRequest(
            risk_sources=risk_sources,
            risk_type=risk_type,
            intensity=1.0,
        )

        return self.run_multi_source_stress_test(stress_request)

    def calculate_resilience_metrics(
        self,
        stress_result: StressTestResponse,
    ) -> Dict[str, Any]:
        risk_scores = list(stress_result.risk_scores.values())
        if not risk_scores:
            return {
                "max_risk": stress_result.max_risk,
                "average_risk": stress_result.average_risk,
                "affected_ratio": stress_result.affected_ratio,
                "resilience_score": 1.0,
            }
        scores_array = np.array(risk_scores, dtype=np.float32)

        high_ratio = (
            stress_result.risk_distribution.high / stress_result.total_nodes
            if stress_result.total_nodes > 0
            else 0.0
        )

        metrics = {
            "max_risk": stress_result.max_risk,
            "average_risk": stress_result.average_risk,
            "median_risk": float(np.median(scores_array)),
            "std_risk": float(np.std(scores_array)),
            "90th_percentile_risk": float(np.percentile(scores_array, 90)),
            "affected_ratio": stress_result.affected_ratio,
            "high_risk_ratio": high_ratio,
            "resilience_score": float(max(0.0, 1.0 - stress_result.average_risk - high_ratio * 0.5)),
            "risk_distribution": {
                "high": stress_result.risk_distribution.high,
                "medium": stress_result.risk_distribution.medium,
                "low": stress_result.risk_distribution.low,
                "none": stress_result.risk_distribution.none,
            },
            "total_nodes": stress_result.total_nodes,
        }

        return metrics

    def get_industry_list(self) -> List[str]:
        try:
            from .graph_service import get_graph_service
            graph_service = get_graph_service()
            return graph_service.get_industries()
        except Exception as e:
            logger.warning(f"Failed to get industry list: {e}")
            return []

    def simulate_cascade_failure(
        self,
        initial_failure_id: str,
        threshold: float = 0.5,
        max_rounds: int = 10,
    ) -> Dict[str, Any]:
        if not self.risk_service.model_loaded or self.risk_service.inference is None:
            raise RuntimeError("GNN model not loaded")

        initial_idx = self.risk_service._get_node_index(initial_failure_id)
        if initial_idx is None:
            raise ValueError(f"Node {initial_failure_id} not found")

        num_nodes = (
            self.risk_service.inference.num_nodes
            if hasattr(self.risk_service.inference, "num_nodes")
            else len(self.risk_service._node_id_map)
        )

        t0 = time.time()
        result = run_cascade_simulation_memory_safe(
            initial_failures=[initial_idx],
            predict_single_fn=self._predict_batch_scores,
            num_nodes=num_nodes,
            id_to_node_map=self.risk_service._id_to_node_map,
            failure_threshold=threshold,
            max_rounds=max_rounds,
            max_new_failures_per_round=settings.max_cascade_new_failures_per_round,
        )

        elapsed = time.time() - t0
        result["elapsed_seconds"] = round(elapsed, 2)
        logger.info(
            f"Cascade simulation completed in {elapsed:.2f}s: "
            f"rounds={result['total_rounds']}, failed={result['total_failed_nodes']}"
        )

        return result


def get_stress_test_service() -> StressTestService:
    return StressTestService()
