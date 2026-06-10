import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.distributions import Categorical
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


@dataclass
class InterventionAction:
    action_type: str  # "cut_edge" or "strengthen_node"
    target_id: str
    secondary_id: Optional[str] = None
    intensity: float = 1.0
    estimated_impact: float = 0.0


@dataclass
class InterventionResult:
    interventions: List[InterventionAction]
    estimated_loss_reduction: float
    estimated_loss_without: float
    estimated_loss_with: float
    priority_order: List[int]
    reasoning: Dict[str, str]


if TORCH_AVAILABLE:
    class InterventionPolicyNetwork(nn.Module):
        def __init__(
            self,
            node_feat_dim: int = 8,
            edge_feat_dim: int = 4,
            hidden_dim: int = 128,
            num_heads: int = 4,
            max_actions: int = 10,
        ):
            super().__init__()
            self.node_feat_dim = node_feat_dim
            self.edge_feat_dim = edge_feat_dim
            self.hidden_dim = hidden_dim
            self.max_actions = max_actions

            self.node_encoder = nn.Sequential(
                nn.Linear(node_feat_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.edge_encoder = nn.Sequential(
                nn.Linear(edge_feat_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

            self.action_type_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2),
            )

            self.node_selection_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

            self.edge_selection_head = nn.Sequential(
                nn.Linear(hidden_dim * 3, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

            self.value_head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(
            self,
            node_features: "torch.Tensor",
            edge_features: "torch.Tensor",
            edge_index: "torch.Tensor",
            risk_scores: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            node_emb = self.node_encoder(node_features)
            edge_emb = self.edge_encoder(edge_features)

            risk_emb = risk_scores.unsqueeze(-1) if risk_scores.dim() == 1 else risk_scores
            node_emb = node_emb + risk_emb

            num_nodes = node_features.size(0)
            num_edges = edge_features.size(0)

            global_feat = torch.cat([
                node_emb.mean(dim=0),
                risk_scores.mean().unsqueeze(0),
            ], dim=-1)
            if global_feat.size(0) < self.hidden_dim * 2:
                pad = torch.zeros(self.hidden_dim * 2 - global_feat.size(0), device=global_feat.device)
                global_feat = torch.cat([global_feat, pad])
            global_feat = global_feat[:self.hidden_dim * 2]

            action_type_logits = self.action_type_head(global_feat)

            node_scores = self.node_selection_head(
                torch.cat([node_emb, global_feat.unsqueeze(0).expand(num_nodes, -1)], dim=-1)
            ).squeeze(-1)

            src_emb = node_emb[edge_index[0]]
            tgt_emb = node_emb[edge_index[1]]
            edge_input = torch.cat([src_emb, tgt_emb, edge_emb], dim=-1)
            edge_scores = self.edge_selection_head(edge_input).squeeze(-1)

            value = self.value_head(global_feat)

            return action_type_logits, node_scores, edge_scores, value

    class PPOTrainer:
        def __init__(
            self,
            policy: InterventionPolicyNetwork,
            lr: float = 3e-4,
            gamma: float = 0.99,
            clip_epsilon: float = 0.2,
            entropy_coef: float = 0.01,
            value_coef: float = 0.5,
        ):
            self.policy = policy
            self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
            self.gamma = gamma
            self.clip_epsilon = clip_epsilon
            self.entropy_coef = entropy_coef
            self.value_coef = value_coef

        def compute_reward(
            self,
            loss_without: float,
            loss_with: float,
            intervention_cost: float,
            num_interventions: int,
        ) -> float:
            loss_reduction = loss_without - loss_with
            cost_penalty = intervention_cost * num_interventions * 0.1
            reward = loss_reduction - cost_penalty
            return reward

        def train_step(self, batch: Dict[str, Any]) -> Dict[str, float]:
            node_features = batch["node_features"]
            edge_features = batch["edge_features"]
            edge_index = batch["edge_index"]
            risk_scores = batch["risk_scores"]
            old_action_log_probs = batch["action_log_probs"]
            rewards = batch["rewards"]
            advantages = batch["advantages"]

            action_type_logits, node_scores, edge_scores, value = self.policy(
                node_features, edge_features, edge_index, risk_scores
            )

            dist = Categorical(logits=action_type_logits)
            new_log_probs = dist.log_prob(batch["action_types"])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_action_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = F.mse_loss(value.squeeze(), rewards)

            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()

            return {
                "policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "entropy": entropy.item(),
                "total_loss": loss.item(),
            }


class InterventionAdvisor:
    def __init__(
        self,
        node_ids: List[str],
        edge_list: List[Tuple[str, str, float, float]],
        node_features: Dict[str, Dict[str, float]],
        risk_scores: Dict[str, float],
        policy_model_path: Optional[str] = None,
    ):
        self.node_ids = node_ids
        self.edge_list = edge_list
        self.node_features = node_features
        self.risk_scores = risk_scores
        self.policy_model_path = policy_model_path

        self.adjacency: Dict[str, List[Tuple[str, float, float]]] = {}
        self.reverse_adj: Dict[str, List[Tuple[str, float, float]]] = {}
        for src, tgt, w, r in edge_list:
            self.adjacency.setdefault(src, []).append((tgt, w, r))
            self.reverse_adj.setdefault(tgt, []).append((src, w, r))

        self.policy_net = None
        if TORCH_AVAILABLE and policy_model_path:
            try:
                self._load_policy(policy_model_path)
            except Exception as e:
                logger.warning(f"Failed to load policy model: {e}")

    def _load_policy(self, path: str):
        pass

    def suggest_interventions(
        self,
        max_interventions: int = 5,
        budget: float = 1.0,
    ) -> InterventionResult:
        cut_edge_candidates = self._rank_cut_edges()
        strengthen_candidates = self._rank_strengthen_nodes()

        all_actions: List[InterventionAction] = []
        for rank, (src, tgt, score, reason) in enumerate(cut_edge_candidates[:max_interventions * 2]):
            all_actions.append(InterventionAction(
                action_type="cut_edge",
                target_id=src,
                secondary_id=tgt,
                intensity=min(1.0, score / budget),
                estimated_impact=score,
            ))
            all_actions[rank]._reason = reason

        for rank, (nid, score, reason) in enumerate(strengthen_candidates[:max_interventions * 2]):
            all_actions.append(InterventionAction(
                action_type="strengthen_node",
                target_id=nid,
                intensity=min(1.0, score / budget),
                estimated_impact=score,
            ))

        all_actions.sort(key=lambda a: a.estimated_impact, reverse=True)

        selected: List[InterventionAction] = []
        remaining_budget = budget
        for action in all_actions:
            cost = self._estimate_intervention_cost(action)
            if cost <= remaining_budget and len(selected) < max_interventions:
                selected.append(action)
                remaining_budget -= cost

        loss_without = self._estimate_total_loss()
        loss_with = self._estimate_loss_with_interventions(selected)

        reasoning: Dict[str, str] = {}
        for i, action in enumerate(selected):
            if action.action_type == "cut_edge":
                reasoning[f"intervention_{i}"] = (
                    f"切断 {action.target_id} → {action.secondary_id} 的供应关系，"
                    f"可启用备选供应商，预计降低损失 {action.estimated_impact:.2%}"
                )
            else:
                reasoning[f"intervention_{i}"] = (
                    f"加强节点 {action.target_id} 的抗风险能力（提前备货/增资），"
                    f"预计降低损失 {action.estimated_impact:.2%}"
                )

        return InterventionResult(
            interventions=selected,
            estimated_loss_reduction=loss_without - loss_with,
            estimated_loss_without=loss_without,
            estimated_loss_with=loss_with,
            priority_order=list(range(len(selected))),
            reasoning=reasoning,
        )

    def _rank_cut_edges(self) -> List[Tuple[str, str, float, str]]:
        bridge_scores: List[Tuple[str, str, float, str]] = []
        for src, tgt, weight, reliability in self.edge_list:
            src_risk = self.risk_scores.get(src, 0)
            tgt_risk = self.risk_scores.get(tgt, 0)

            if src_risk < 0.01 and tgt_risk < 0.01:
                continue

            src_feats = self.node_features.get(src, {})
            tgt_feats = self.node_features.get(tgt, {})

            downstream_count = len(self.adjacency.get(tgt, []))
            tgt_alternatives = int(tgt_feats.get("alternative_suppliers", 0))
            tgt_financial = tgt_feats.get("financial_health", 0.5)

            max_cascade = self._estimate_cascade_score(tgt, depth=3, visited=set())

            bridge_score = (
                weight * reliability * 0.3
                + max(src_risk, tgt_risk) * 0.35
                + (1.0 - tgt_financial) * 0.15
                + max_cascade * 0.2
            )

            if tgt_alternatives > 0:
                bridge_score *= 1.3

            reason = (
                f"边权重={weight:.2f}, 可靠性={reliability:.2f}, "
                f"源风险={src_risk:.2f}, 级联影响={max_cascade:.2f}, "
                f"目标备选供应商={tgt_alternatives}"
            )

            bridge_scores.append((src, tgt, bridge_score, reason))

        bridge_scores.sort(key=lambda x: x[2], reverse=True)
        return bridge_scores

    def _rank_strengthen_nodes(self) -> List[Tuple[str, float, str]]:
        node_scores: List[Tuple[str, float, str]] = []
        for nid in self.node_ids:
            risk = self.risk_scores.get(nid, 0)
            if risk < 0.05:
                continue

            feats = self.node_features.get(nid, {})
            financial = feats.get("financial_health", 0.5)
            inventory = feats.get("inventory", 0.5)
            alternatives = int(feats.get("alternative_suppliers", 0))

            downstream_impact = 0
            for neighbor_id, w, r in self.adjacency.get(nid, []):
                neighbor_risk = self.risk_scores.get(neighbor_id, 0)
                downstream_impact += w * (1 + neighbor_risk)

            vulnerability = (1.0 - financial) * 0.3 + (1.0 - inventory) * 0.25 + (1.0 - min(alternatives / 3.0, 1.0)) * 0.2

            strengthen_score = risk * 0.35 + vulnerability * 0.25 + downstream_impact * 0.25 + (1.0 - financial) * 0.15

            reason = (
                f"风险={risk:.2f}, 脆弱性={vulnerability:.2f}, "
                f"下游影响={downstream_impact:.2f}, 财务健康={financial:.2f}"
            )

            node_scores.append((nid, strengthen_score, reason))

        node_scores.sort(key=lambda x: x[1], reverse=True)
        return node_scores

    def _estimate_cascade_score(self, start_node: str, depth: int, visited: set) -> float:
        if depth <= 0 or start_node in visited:
            return 0.0
        visited.add(start_node)

        score = 0.0
        for neighbor_id, weight, reliability in self.adjacency.get(start_node, []):
            neighbor_risk = self.risk_scores.get(neighbor_id, 0.1)
            score += weight * reliability * neighbor_risk
            score += self._estimate_cascade_score(neighbor_id, depth - 1, visited) * 0.5
        return score

    def _estimate_total_loss(self) -> float:
        total = 0.0
        for nid, risk in self.risk_scores.items():
            feats = self.node_features.get(nid, {})
            financial = feats.get("financial_health", 0.5)
            scale = feats.get("scale", 1.0)
            total += risk * (1.0 - financial) * scale
        return total

    def _estimate_loss_with_interventions(self, interventions: List[InterventionAction]) -> float:
        effective_risks = dict(self.risk_scores)
        cut_edge_set = set()

        for action in interventions:
            if action.action_type == "cut_edge" and action.secondary_id:
                cut_edge_set.add((action.target_id, action.secondary_id))
                cut_edge_set.add((action.secondary_id, action.target_id))
            elif action.action_type == "strengthen_node":
                effective_risks[action.target_id] = max(
                    0, effective_risks.get(action.target_id, 0) * (1.0 - action.estimated_impact * 0.6)
                )

        for src, tgt, weight, reliability in self.edge_list:
            if (src, tgt) in cut_edge_set:
                tgt_feats = self.node_features.get(tgt, {})
                alternatives = int(tgt_feats.get("alternative_suppliers", 0))
                if alternatives > 0:
                    effective_risks[tgt] = max(0, effective_risks.get(tgt, 0) * (1.0 - weight * 0.5))

        total = 0.0
        for nid, risk in effective_risks.items():
            feats = self.node_features.get(nid, {})
            financial = feats.get("financial_health", 0.5)
            scale = feats.get("scale", 1.0)
            total += risk * (1.0 - financial) * scale
        return total

    def _estimate_intervention_cost(self, action: InterventionAction) -> float:
        if action.action_type == "cut_edge":
            tgt_feats = self.node_features.get(action.secondary_id or action.target_id, {})
            alternatives = int(tgt_feats.get("alternative_suppliers", 0))
            if alternatives > 0:
                return 0.1 + 0.05 / alternatives
            return 0.5
        else:
            feats = self.node_features.get(action.target_id, {})
            financial = feats.get("financial_health", 0.5)
            return 0.2 * (1.1 - financial)
