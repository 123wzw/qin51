import os
import sys
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

import numpy as np

from .config import settings
from .models import (
    RiskSimulationRequest,
    RiskSimulationResponse,
    RiskSource,
    PropagationPath,
)

logger = logging.getLogger(__name__)


class RiskService:
    _instance: Optional["RiskService"] = None
    _inference = None
    _optimized_inference = None
    _node_id_map: Dict[str, int] = {}
    _id_to_node_map: Dict[int, str] = {}
    _model_loaded: bool = False
    _sync_manager = None
    _pyg_data = None

    def __new__(cls) -> "RiskService":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self) -> None:
        try:
            gnn_model_path = Path(__file__).parent.parent.parent / "gnn_model"
            if str(gnn_model_path) not in sys.path:
                sys.path.insert(0, str(gnn_model_path.parent))

            if settings.use_mock_data:
                self._load_mock_model()
            else:
                self._load_real_model()

            if settings.graph_sync_enabled and not settings.use_mock_data:
                self._setup_sync_manager()

        except Exception as e:
            logger.warning(f"Failed to load GNN model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self._model_loaded = False

    def _setup_sync_manager(self) -> None:
        try:
            from gnn_model.graph_sync_manager import GraphSyncManager

            try:
                from .database import get_neo4j_manager
                neo4j_mgr = get_neo4j_manager()
            except Exception:
                neo4j_mgr = None

            def on_structure_change(changes):
                logger.warning(
                    f"Graph structure changed ({len(changes)} changes). "
                    f"Triggering full model reload."
                )
                self._schedule_full_reload()

            def on_feature_change(changes):
                logger.info(f"Graph features updated ({len(changes)} changes)")
                if self._optimized_inference:
                    try:
                        self._optimized_inference.invalidate_cache()
                    except Exception:
                        pass

            self._sync_manager = GraphSyncManager(
                neo4j_manager=neo4j_mgr,
                sync_interval_seconds=settings.graph_sync_interval_seconds,
                state_file=settings.graph_sync_state_file,
                on_graph_structure_change=on_structure_change,
                on_feature_change=on_feature_change,
            )

            def get_inf():
                return self._optimized_inference

            self._sync_manager.start_background_sync(
                get_inference_fn=get_inf,
                interval_seconds=settings.graph_sync_interval_seconds,
            )
            logger.info("Graph sync manager initialized")

        except Exception as e:
            logger.warning(f"Failed to setup graph sync manager: {e}")

    def _schedule_full_reload(self) -> None:
        try:
            logger.info("Scheduling full graph/model reload...")
            self._model_loaded = False
            self._inference = None
            self._optimized_inference = None
            self._node_id_map.clear()
            self._id_to_node_map.clear()
            self._pyg_data = None

            if settings.use_mock_data:
                self._load_mock_model()
            else:
                self._load_real_model()
            logger.info("Full reload complete")
        except Exception as e:
            logger.error(f"Full reload failed: {e}")

    def _load_mock_model(self) -> None:
        try:
            from gnn_model.data_utils import generate_mock_graph
            from gnn_model.model import RiskPropagationGNN
            import torch

            data, node_id_map = generate_mock_graph(
                num_nodes=settings.mock_num_nodes,
                num_edges=settings.mock_num_edges,
                num_industries=settings.mock_num_industries,
            )
            self._pyg_data = data
            self._node_id_map = {str(k): v for k, v in node_id_map.items()}
            self._id_to_node_map = {v: str(k) for k, v in node_id_map.items()}

            in_channels = data.x.size(1) + 1

            model = RiskPropagationGNN(
                in_channels=in_channels,
                hidden_channels=64,
                num_layers=3,
                dropout=0.0,
                layer_type="custom",
            )

            checkpoint_path = Path(settings.gnn_model_path)
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=settings.gnn_device)
                model.load_state_dict(checkpoint["model_state_dict"])

            model.eval()
            device = settings.gnn_device

            class UnifiedMockInference:
                def __init__(self, m, d, dev, id_to_node_map, node_id_map_inner):
                    self.model = m
                    self.data = d.to(dev)
                    self.device = dev
                    self.id_to_node_map = id_to_node_map
                    self._node_id_map = node_id_map_inner
                    self.num_nodes = d.num_nodes
                    self.edge_index = d.edge_index
                    self.edge_weight = d.edge_weight
                    self.edge_attr = d.edge_attr
                    self.x = d.x.to(dev)
                    self.cache = {}

                def invalidate_cache(self):
                    self.cache.clear()

                def get_stats(self):
                    return {"mode": "mock"}

                def predict_batch(self, src_indices, intensities):
                    import torch as _t
                    x = self.data.x.clone()
                    si = _t.zeros(x.size(0), 1, device=self.device)
                    for s, i in zip(src_indices, intensities):
                        si[s] = i
                    x_aug = _t.cat([x, si], dim=1)
                    with _t.no_grad():
                        scores = self.model(x_aug, self.edge_index).squeeze()
                    return scores.cpu().numpy()

                def predict(self, source_indices, intensities=None, force_fullgraph=False):
                    import time as _t
                    t0 = _t.time()
                    if intensities is None:
                        intensities = [1.0] * len(source_indices)
                    source_indices = [int(s) for s in source_indices]
                    intensities = [float(i) for i in intensities]

                    cache_key = tuple(sorted(zip(source_indices, intensities)))
                    if cache_key in self.cache:
                        cached = self.cache[cache_key]
                        return {
                            **cached,
                            "_cache_hit": True,
                            "elapsed_ms": (_t.time() - t0) * 1000,
                        }

                    risk_scores = self.predict_batch(source_indices, intensities)

                    high_risk_indices = np.argsort(risk_scores)[::-1]
                    high_risk_nodes = [
                        {
                            "node_id": self.id_to_node_map[int(idx)],
                            "risk_score": float(risk_scores[idx]),
                        }
                        for idx in high_risk_indices
                        if risk_scores[idx] > 0.01
                    ][:500]

                    result = {
                        "risk_scores": risk_scores,
                        "high_risk_nodes": high_risk_nodes,
                        "max_risk": float(np.max(risk_scores)),
                        "average_risk": float(np.mean(risk_scores)),
                        "source_nodes": [
                            {"node_id": self.id_to_node_map[int(s)], "intensity": float(i)}
                            for s, i in zip(source_indices, intensities)
                        ],
                        "subgraph_used": False,
                        "_cache_hit": False,
                        "elapsed_ms": (_t.time() - t0) * 1000,
                    }
                    self.cache[cache_key] = {
                        k: v for k, v in result.items() if not k.startswith("_")
                    }
                    if len(self.cache) > 1024:
                        for k in list(self.cache.keys())[:512]:
                            del self.cache[k]
                    return result

                def calculate_distribution(self, risk_scores):
                    scores = risk_scores
                    return {
                        "high": int(np.sum(scores > 0.5)),
                        "medium": int(np.sum((scores > 0.2) & (scores <= 0.5))),
                        "low": int(np.sum((scores > 0.01) & (scores <= 0.2))),
                        "none": int(self.num_nodes - np.sum(scores > 0.01)),
                    }

            self._optimized_inference = UnifiedMockInference(
                model, data, device, self._id_to_node_map, self._node_id_map
            )
            self._model_loaded = True
            logger.info(
                f"Mock GNN model loaded successfully ({settings.mock_num_nodes} nodes, "
                f"{settings.mock_num_edges} edges)"
            )
        except Exception as e:
            logger.error(f"Failed to load mock model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self._model_loaded = False

    def _load_real_model(self) -> None:
        try:
            from gnn_model.data_utils import load_graph_from_neo4j

            data, node_id_map = load_graph_from_neo4j(
                uri=settings.neo4j_uri,
                user=settings.neo4j_user,
                password=settings.neo4j_password,
                database=settings.neo4j_database,
            )
            self._pyg_data = data
            self._node_id_map = {str(k): v for k, v in node_id_map.items()}
            self._id_to_node_map = {v: str(k) for k, v in node_id_map.items()}

            model_path = Path(settings.gnn_model_path)
            if not model_path.is_absolute():
                model_path = Path(__file__).parent.parent.parent / settings.gnn_model_path

            if settings.gnn_use_optimized_inference:
                from gnn_model.optimized_inference import OptimizedRiskInference

                self._optimized_inference = OptimizedRiskInference(
                    model_path=str(model_path),
                    data=data,
                    device=settings.gnn_device,
                    use_subgraph_sampling=settings.gnn_use_subgraph_sampling,
                    use_quantization=settings.gnn_use_quantization,
                    cache_size=settings.gnn_cache_size,
                    subgraph_hops=settings.gnn_subgraph_hops,
                )
                stats = self._optimized_inference.get_stats()
                logger.info(f"Optimized GNN inference loaded: {stats}")
            else:
                from gnn_model.inference import RiskInference
                self._inference = RiskInference(
                    model_path=str(model_path),
                    data=data,
                    device=settings.gnn_device,
                )

            self._model_loaded = True
            logger.info(
                f"GNN model loaded successfully ({data.num_nodes} nodes)"
            )
        except Exception as e:
            logger.error(f"Failed to load real GNN model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            self._model_loaded = False

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    @property
    def inference(self):
        return self._optimized_inference or self._inference

    def _get_node_index(self, node_id: str) -> Optional[int]:
        return self._node_id_map.get(str(node_id))

    def _call_torchserve(
        self,
        source_indices: List[int],
        source_intensities: List[float],
    ) -> Optional[Dict[str, Any]]:
        try:
            import requests
            payload = {"sources": source_indices, "intensities": source_intensities}
            response = requests.post(
                settings.torchserve_url, json=payload, timeout=30
            )
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.warning(f"TorchServe call failed: {e}")
        return None

    def simulate_risk(
        self,
        request: RiskSimulationRequest,
    ) -> RiskSimulationResponse:
        if not self._model_loaded or self.inference is None:
            raise RuntimeError("GNN model not loaded")

        node_idx = self._get_node_index(request.risk_source.node_id)
        if node_idx is None:
            raise ValueError(f"Node {request.risk_source.node_id} not found")

        intensity = request.risk_source.intensity
        risk_type = request.risk_type

        multipliers = {
            "bankruptcy": 1.0, "fire": 0.8, "trade_sanction": 0.9,
            "supply_disruption": 0.7, "random_disruption": 0.85, "cascade": 1.0,
        }
        intensity = intensity * multipliers.get(risk_type, 1.0)

        use_torchserve = settings.gnn_use_torchserve and not settings.use_mock_data
        if use_torchserve:
            ts_result = self._call_torchserve([node_idx], [intensity])
            if ts_result is not None:
                risk_scores = ts_result.get("risk_scores", {})
                high_risk_nodes = ts_result.get("high_risk_nodes", [])
                propagation_paths = ts_result.get("propagation_paths", [])
                max_risk = ts_result.get("max_risk", 0.0)
            else:
                use_torchserve = False

        if not use_torchserve:
            result = self.inference.predict(
                source_indices=[node_idx], intensities=[intensity]
            )

            risk_scores_np = result["risk_scores"]
            high_risk_nodes = result["high_risk_nodes"]
            max_risk = result["max_risk"]

            if isinstance(risk_scores_np, dict):
                risk_scores = risk_scores_np
            else:
                risk_scores = {
                    self._id_to_node_map[i]: float(risk_scores_np[i])
                    for i in range(len(risk_scores_np))
                    if risk_scores_np[i] > 0.005
                }

            propagation_paths = self._extract_propagation_paths(
                node_idx, risk_scores_np if isinstance(risk_scores_np, np.ndarray) else None
            )

        paths = []
        for p in propagation_paths:
            paths.append(
                PropagationPath(
                    path=p["path"], path_risk=p["path_risk"], end_risk=p["end_risk"]
                )
            )

        total_affected = sum(1 for s in risk_scores.values() if s > 0.01)

        return RiskSimulationResponse(
            risk_source=request.risk_source,
            risk_type=risk_type,
            risk_scores=risk_scores,
            high_risk_nodes=high_risk_nodes,
            propagation_paths=paths,
            max_risk=max_risk,
            total_affected_nodes=total_affected,
        )

    def _extract_propagation_paths(
        self, source_idx: int, risk_scores: Optional[np.ndarray], top_k: int = 5
    ):
        if risk_scores is None:
            return []

        try:
            from collections import deque
            edge_index = self.inference.edge_index.cpu().numpy()
            edge_weight = (
                self.inference.edge_weight.cpu().numpy()
                if self.inference.edge_weight is not None
                else np.ones(edge_index.shape[1])
            )

            adj = [[] for _ in range(self.inference.num_nodes)]
            for e in range(edge_index.shape[1]):
                adj[edge_index[0, e]].append((edge_index[1, e], edge_weight[e]))

            paths = []
            queue: deque = deque([([source_idx], 1.0)])
            visited = set()

            while queue and len(paths) < top_k * 10:
                path, pr = queue.popleft()
                cur = path[-1]
                if len(path) > 1:
                    paths.append(
                        {
                            "path": [self._id_to_node_map.get(int(p), str(p)) for p in path],
                            "path_risk": float(pr),
                            "end_risk": float(risk_scores[cur]) if cur < len(risk_scores) else 0,
                        }
                    )
                if len(path) > 3:
                    continue
                for nb, w in adj[cur]:
                    if nb not in visited:
                        nr = pr * w * 0.7
                        if nr > 0.01:
                            queue.append((path + [nb], nr))
                            visited.add(nb)

            paths.sort(key=lambda x: x["end_risk"], reverse=True)
            return paths[:top_k]
        except Exception as e:
            logger.debug(f"Path extraction failed: {e}")
            return []

    def get_sync_status(self) -> Dict[str, Any]:
        if self._sync_manager:
            return self._sync_manager.get_status()
        return {"enabled": False, "mode": "mock" if settings.use_mock_data else "manual"}

    def get_inference_stats(self) -> Dict[str, Any]:
        if self._optimized_inference and hasattr(self._optimized_inference, "get_stats"):
            return self._optimized_inference.get_stats()
        return {"mode": "basic"}

    def trigger_sync(self, force_full: bool = False) -> Dict[str, Any]:
        if not self._sync_manager:
            return {"success": False, "message": "Sync manager not available"}
        return self._sync_manager.sync_once(
            inference_instance=self._optimized_inference, force_full=force_full
        )

    def get_risk_types(self) -> List[Dict[str, str]]:
        return [
            {
                "id": "bankruptcy",
                "name": "企业破产",
                "description": "模拟企业破产对供应链的影响，风险强度最高",
                "intensity_multiplier": "1.0",
            },
            {
                "id": "fire",
                "name": "火灾事故",
                "description": "模拟工厂火灾等突发事件，风险强度中等",
                "intensity_multiplier": "0.8",
            },
            {
                "id": "trade_sanction",
                "name": "贸易制裁",
                "description": "模拟贸易制裁对相关企业的影响",
                "intensity_multiplier": "0.9",
            },
            {
                "id": "supply_disruption",
                "name": "供应中断",
                "description": "模拟原材料供应中断",
                "intensity_multiplier": "0.7",
            },
        ]


def get_risk_service() -> RiskService:
    return RiskService()
