import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Any, Callable, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class NodeState(Enum):
    HEALTHY = "healthy"
    EXPOSED = "exposed"
    RESISTING = "resisting"
    INFECTED = "infected"
    RECOVERED = "recovered"


@dataclass
class EnterpriseState:
    node_id: str
    node_idx: int
    state: NodeState = NodeState.HEALTHY
    risk_score: float = 0.0
    resistance: float = 0.0
    inventory: float = 0.5
    alternative_suppliers: int = 0
    financial_health: float = 0.5
    exposure_time: int = -1
    resistance_start_time: int = -1
    infection_time: int = -1
    recovery_time: int = -1
    cumulative_loss: float = 0.0


@dataclass
class SimulationEvent:
    time_step: int
    event_type: str
    source_id: str
    target_id: str
    propagation_prob: float
    actual_result: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TimeStepSnapshot:
    time_step: int
    node_states: Dict[str, str]
    risk_scores: Dict[str, float]
    new_infections: List[str]
    new_resistances: List[str]
    new_recoveries: List[str]
    events: List[SimulationEvent]
    total_loss: float
    statistics: Dict[str, int]


class DiscreteEventSimulator:
    def __init__(
        self,
        node_ids: List[str],
        edge_list: List[Tuple[str, str, float, float]],
        node_features: Dict[str, Dict[str, float]],
        gnn_predict_fn: Optional[Callable] = None,
        num_time_steps: int = 20,
        inventory_decay_rate: float = 0.15,
        resistance_threshold: float = 0.35,
        infection_threshold: float = 0.55,
        recovery_threshold: float = 0.15,
        alternative_supplier_bonus: float = 0.12,
        seed: Optional[int] = None,
    ):
        self.rng = np.random.RandomState(seed or int(time.time()) % (2**31))
        self.num_time_steps = num_time_steps
        self.inventory_decay_rate = inventory_decay_rate
        self.resistance_threshold = resistance_threshold
        self.infection_threshold = infection_threshold
        self.recovery_threshold = recovery_threshold
        self.alternative_supplier_bonus = alternative_supplier_bonus
        self.gnn_predict_fn = gnn_predict_fn

        self.enterprise_states: Dict[str, EnterpriseState] = {}
        for i, nid in enumerate(node_ids):
            feats = node_features.get(nid, {})
            self.enterprise_states[nid] = EnterpriseState(
                node_id=nid,
                node_idx=i,
                inventory=feats.get("inventory", 0.5),
                alternative_suppliers=int(feats.get("alternative_suppliers", 0)),
                financial_health=feats.get("financial_health", 0.5),
            )

        self.adjacency: Dict[str, List[Tuple[str, float, float]]] = {}
        for src, tgt, weight, reliability in edge_list:
            if src not in self.adjacency:
                self.adjacency[src] = []
            self.adjacency[src].append((tgt, weight, reliability))

        self.snapshots: List[TimeStepSnapshot] = []
        self.events_log: List[SimulationEvent] = []
        self.interventions: Dict[str, Any] = {}

    def set_interventions(
        self,
        cut_edges: Optional[List[Tuple[str, str]]] = None,
        strengthened_nodes: Optional[Dict[str, float]] = None,
    ):
        self.interventions = {
            "cut_edges": set((s, t) for s, t in (cut_edges or [])),
            "strengthened_nodes": strengthened_nodes or {},
        }
        if strengthened_nodes:
            for nid, boost in strengthened_nodes.items():
                if nid in self.enterprise_states:
                    es = self.enterprise_states[nid]
                    es.financial_health = min(1.0, es.financial_health + boost * 0.3)
                    es.inventory = min(1.0, es.inventory + boost * 0.2)

    def _is_edge_cut(self, src: str, tgt: str) -> bool:
        cut = self.interventions.get("cut_edges", set())
        return (src, tgt) in cut or (tgt, src) in cut

    def _calculate_resistance(self, es: EnterpriseState, time_step: int) -> float:
        base = es.financial_health * 0.4 + es.inventory * 0.35
        alt_bonus = min(es.alternative_suppliers * self.alternative_supplier_bonus, 0.35)
        intervention_boost = self.interventions.get("strengthened_nodes", {}).get(es.node_id, 0.0)
        inventory_factor = max(0, 1.0 - self.inventory_decay_rate * max(0, time_step - es.exposure_time) / self.num_time_steps) if es.exposure_time >= 0 else 1.0
        total = (base + alt_bonus + intervention_boost) * inventory_factor
        return min(1.0, max(0.0, total))

    def _get_gnn_propagation_prob(
        self, source_id: str, target_id: str, source_risk: float, edge_weight: float, edge_reliability: float
    ) -> float:
        if self.gnn_predict_fn is not None:
            try:
                return self.gnn_predict_fn(source_id, target_id, source_risk, edge_weight, edge_reliability)
            except Exception:
                pass
        return source_risk * edge_weight * edge_reliability * 0.7

    def _apply_gnn_batch(self, infected_indices: List[int], intensities: List[float]) -> Optional[np.ndarray]:
        if self.gnn_predict_fn is None:
            return None
        try:
            return self.gnn_predict_fn(infected_indices, intensities)
        except Exception:
            return None

    def run(
        self,
        initial_sources: List[Tuple[str, float]],
    ) -> List[TimeStepSnapshot]:
        for nid, intensity in initial_sources:
            if nid in self.enterprise_states:
                es = self.enterprise_states[nid]
                es.state = NodeState.INFECTED
                es.risk_score = intensity
                es.infection_time = 0
                es.cumulative_loss = intensity * (1.0 - es.financial_health)

        self.snapshots = []
        self.events_log = []

        self._record_snapshot(0, initial_infections=[nid for nid, _ in initial_sources])

        for t in range(1, self.num_time_steps + 1):
            new_infections = []
            new_resistances = []
            new_recoveries = []
            step_events: List[SimulationEvent] = []

            infected_nodes = [
                es for es in self.enterprise_states.values()
                if es.state == NodeState.INFECTED
            ]

            infected_indices = [es.node_idx for es in infected_nodes]
            infected_intensities = [es.risk_score for es in infected_nodes]
            gnn_scores = self._apply_gnn_batch(infected_indices, infected_intensities)

            for es_inf in infected_nodes:
                es_inf.inventory = max(0, es_inf.inventory - self.inventory_decay_rate * es_inf.risk_score)
                es_inf.cumulative_loss += es_inf.risk_score * 0.1 * (1.0 - es_inf.financial_health)

                if es_inf.risk_score < self.recovery_threshold and es_inf.infection_time > 0 and (t - es_inf.infection_time) > 2:
                    new_recoveries.append(es_inf.node_id)
                    continue

                neighbors = self.adjacency.get(es_inf.node_id, [])
                for neighbor_id, edge_weight, edge_reliability in neighbors:
                    if self._is_edge_cut(es_inf.node_id, neighbor_id):
                        continue

                    es_target = self.enterprise_states.get(neighbor_id)
                    if es_target is None:
                        continue
                    if es_target.state in (NodeState.INFECTED, NodeState.RECOVERED):
                        continue

                    if gnn_scores is not None and es_target.node_idx < len(gnn_scores):
                        propagation_prob = float(gnn_scores[es_target.node_idx]) * edge_weight
                    else:
                        propagation_prob = self._get_gnn_propagation_prob(
                            es_inf.node_id, neighbor_id, es_inf.risk_score, edge_weight, edge_reliability
                        )

                    resistance = self._calculate_resistance(es_target, t)
                    es_target.resistance = resistance
                    effective_prob = propagation_prob * (1.0 - resistance)

                    roll = self.rng.random()
                    if roll < effective_prob:
                        if es_target.state == NodeState.HEALTHY:
                            es_target.state = NodeState.EXPOSED
                            es_target.exposure_time = t

                        transition_roll = self.rng.random()
                        if transition_roll < effective_prob * 1.5:
                            if effective_prob > self.infection_threshold:
                                es_target.state = NodeState.INFECTED
                                es_target.risk_score = min(1.0, propagation_prob * 1.2)
                                es_target.infection_time = t
                                es_target.cumulative_loss += propagation_prob * (1.0 - es_target.financial_health) * 0.5
                                new_infections.append(es_target.node_id)
                                step_events.append(SimulationEvent(
                                    time_step=t, event_type="infection",
                                    source_id=es_inf.node_id, target_id=neighbor_id,
                                    propagation_prob=propagation_prob,
                                    actual_result="infected",
                                    details={"resistance": resistance, "effective_prob": effective_prob},
                                ))
                            else:
                                es_target.state = NodeState.RESISTING
                                es_target.resistance_start_time = t
                                es_target.risk_score = propagation_prob * 0.6
                                new_resistances.append(es_target.node_id)
                                step_events.append(SimulationEvent(
                                    time_step=t, event_type="resistance",
                                    source_id=es_inf.node_id, target_id=neighbor_id,
                                    propagation_prob=propagation_prob,
                                    actual_result="resisting",
                                    details={"resistance": resistance, "effective_prob": effective_prob},
                                ))
                    elif es_target.state == NodeState.EXPOSED:
                        step_events.append(SimulationEvent(
                            time_step=t, event_type="exposure_blocked",
                            source_id=es_inf.node_id, target_id=neighbor_id,
                            propagation_prob=propagation_prob,
                            actual_result="blocked",
                            details={"resistance": resistance},
                        ))

            for nid in new_recoveries:
                es = self.enterprise_states[nid]
                es.state = NodeState.RECOVERED
                es.risk_score = 0.0
                es.recovery_time = t

            for nid in new_resistances:
                es = self.enterprise_states[nid]
                es.inventory = max(0, es.inventory - self.inventory_decay_rate * 0.5)
                if es.risk_score < self.recovery_threshold and (t - es.resistance_start_time) > 2:
                    es.state = NodeState.RECOVERED
                    es.risk_score = 0.0
                    es.recovery_time = t
                    if nid not in new_recoveries:
                        new_recoveries.append(nid)

            self.events_log.extend(step_events)
            self._record_snapshot(
                t,
                new_infections=new_infections,
                new_resistances=new_resistances,
                new_recoveries=new_recoveries,
                events=step_events,
            )

            active_infected = sum(1 for es in self.enterprise_states.values() if es.state == NodeState.INFECTED)
            if active_infected == 0:
                for rt in range(t + 1, self.num_time_steps + 1):
                    self._record_snapshot(rt, new_recoveries=[])
                break

        return self.snapshots

    def _record_snapshot(
        self,
        time_step: int,
        new_infections: Optional[List[str]] = None,
        new_resistances: Optional[List[str]] = None,
        new_recoveries: Optional[List[str]] = None,
        events: Optional[List[SimulationEvent]] = None,
        initial_infections: Optional[List[str]] = None,
    ) -> TimeStepSnapshot:
        new_infections = new_infections or []
        new_resistances = new_resistances or []
        new_recoveries = new_recoveries or []
        events = events or []
        if initial_infections:
            new_infections = initial_infections

        node_states = {nid: es.state.value for nid, es in self.enterprise_states.items()}
        risk_scores = {nid: round(es.risk_score, 4) for nid, es in self.enterprise_states.items() if es.risk_score > 0.001}
        total_loss = sum(es.cumulative_loss for es in self.enterprise_states.values())

        stats = {
            "healthy": sum(1 for s in node_states.values() if s == "healthy"),
            "exposed": sum(1 for s in node_states.values() if s == "exposed"),
            "resisting": sum(1 for s in node_states.values() if s == "resisting"),
            "infected": sum(1 for s in node_states.values() if s == "infected"),
            "recovered": sum(1 for s in node_states.values() if s == "recovered"),
        }

        snapshot = TimeStepSnapshot(
            time_step=time_step,
            node_states=node_states,
            risk_scores=risk_scores,
            new_infections=new_infections,
            new_resistances=new_resistances,
            new_recoveries=new_recoveries,
            events=events,
            total_loss=round(total_loss, 4),
            statistics=stats,
        )
        self.snapshots.append(snapshot)
        return snapshot

    def get_summary(self) -> Dict[str, Any]:
        if not self.snapshots:
            return {}
        final = self.snapshots[-1]
        peak_infections = max((s.statistics.get("infected", 0) for s in self.snapshots), default=0)
        peak_step = next((s.time_step for s in self.snapshots if s.statistics.get("infected", 0) == peak_infections), 0)
        return {
            "total_time_steps": len(self.snapshots),
            "peak_infections": peak_infections,
            "peak_step": peak_step,
            "final_statistics": final.statistics,
            "total_loss": final.total_loss,
            "total_events": len(self.events_log),
            "infection_timeline": [
                {"step": s.time_step, "infected": s.statistics.get("infected", 0), "resisting": s.statistics.get("resisting", 0), "recovered": s.statistics.get("recovered", 0)}
                for s in self.snapshots
            ],
        }
