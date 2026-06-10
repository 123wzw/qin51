from typing import List, Optional, Dict, Tuple
import logging

from .config import settings
from .database import get_neo4j_manager
from .models import (
    CompanyNode,
    SupplyEdge,
    GraphData,
    CompanyDetail,
    NodeMetrics,
)

logger = logging.getLogger(__name__)


class GraphService:
    def __init__(self):
        self.neo4j = get_neo4j_manager()

    def get_graph_data(
        self,
        limit: Optional[int] = None,
        industry: Optional[str] = None,
        min_risk: Optional[float] = None,
    ) -> GraphData:
        if limit is None:
            limit = settings.max_graph_nodes

        where_clauses = []
        params: Dict = {"limit": limit}

        if industry:
            where_clauses.append("c.industry = $industry")
            params["industry"] = industry

        if min_risk is not None:
            where_clauses.append("c.risk_score >= $min_risk")
            params["min_risk"] = min_risk

        where_str = ""
        if where_clauses:
            where_str = "WHERE " + " AND ".join(where_clauses)

        node_query = f"""
            MATCH (c:Company)
            {where_str}
            RETURN id(c) AS id, c.name AS name, c.industry AS industry,
                   c.scale AS scale, c.financial_health AS financial_health,
                   c.risk_score AS risk_score, c.location AS location
            ORDER BY c.risk_score DESC
            LIMIT $limit
        """

        nodes_data = self.neo4j.execute_read(node_query, params)
        node_ids = [str(n["id"]) for n in nodes_data]

        nodes = []
        for n in nodes_data:
            nodes.append(
                CompanyNode(
                    id=str(n["id"]),
                    name=n["name"],
                    industry=n["industry"],
                    scale=float(n["scale"]) if n["scale"] is not None else 0.0,
                    financial_health=float(n["financial_health"]) if n["financial_health"] is not None else 0.5,
                    risk_score=float(n["risk_score"]) if n["risk_score"] is not None else 0.0,
                    location=n.get("location"),
                )
            )

        if len(node_ids) == 0:
            return GraphData(nodes=[], edges=[], total_nodes=0, total_edges=0)

        edge_query = """
            MATCH (a:Company)-[r:SUPPLIES]->(b:Company)
            WHERE id(a) IN $node_ids AND id(b) IN $node_ids
            RETURN id(a) AS source, id(b) AS target, r.weight AS weight,
                   r.reliability AS reliability, r.product_type AS product_type,
                   r.volume AS volume, r.contract_duration AS contract_duration
        """

        edges_data = self.neo4j.execute_read(edge_query, {"node_ids": [int(nid) for nid in node_ids]})

        edges = []
        for e in edges_data:
            edges.append(
                SupplyEdge(
                    source=str(e["source"]),
                    target=str(e["target"]),
                    weight=float(e["weight"]) if e["weight"] is not None else 0.5,
                    reliability=float(e["reliability"]) if e["reliability"] is not None else 0.8,
                    product_type=e.get("product_type"),
                    volume=float(e["volume"]) if e.get("volume") is not None else None,
                    contract_duration=e.get("contract_duration"),
                )
            )

        count_query = "MATCH (c:Company) RETURN count(c) AS total"
        total_nodes = self.neo4j.execute_read(count_query)[0]["total"]

        edge_count_query = "MATCH ()-[r:SUPPLIES]->() RETURN count(r) AS total"
        total_edges = self.neo4j.execute_read(edge_count_query)[0]["total"]

        return GraphData(
            nodes=nodes,
            edges=edges,
            total_nodes=total_nodes,
            total_edges=total_edges,
        )

    def get_node_detail(self, node_id: str) -> Optional[CompanyDetail]:
        query = """
            MATCH (c:Company)
            WHERE id(c) = $node_id
            RETURN id(c) AS id, c.name AS name, c.industry AS industry,
                   c.scale AS scale, c.financial_health AS financial_health,
                   c.risk_score AS risk_score, c.location AS location
        """

        result = self.neo4j.execute_read(query, {"node_id": int(node_id)})
        if not result:
            return None

        n = result[0]
        node = CompanyNode(
            id=str(n["id"]),
            name=n["name"],
            industry=n["industry"],
            scale=float(n["scale"]) if n["scale"] is not None else 0.0,
            financial_health=float(n["financial_health"]) if n["financial_health"] is not None else 0.5,
            risk_score=float(n["risk_score"]) if n["risk_score"] is not None else 0.0,
            location=n.get("location"),
        )

        suppliers_query = """
            MATCH (s:Company)-[:SUPPLIES]->(c:Company)
            WHERE id(c) = $node_id
            RETURN id(s) AS id, s.name AS name, s.industry AS industry,
                   s.scale AS scale, s.financial_health AS financial_health,
                   s.risk_score AS risk_score
            ORDER BY s.risk_score DESC
        """
        suppliers_data = self.neo4j.execute_read(suppliers_query, {"node_id": int(node_id)})
        suppliers = []
        for s in suppliers_data:
            suppliers.append(
                CompanyNode(
                    id=str(s["id"]),
                    name=s["name"],
                    industry=s["industry"],
                    scale=float(s["scale"]) if s["scale"] is not None else 0.0,
                    financial_health=float(s["financial_health"]) if s["financial_health"] is not None else 0.5,
                    risk_score=float(s["risk_score"]) if s["risk_score"] is not None else 0.0,
                )
            )

        customers_query = """
            MATCH (c:Company)-[:SUPPLIES]->(cust:Company)
            WHERE id(c) = $node_id
            RETURN id(cust) AS id, cust.name AS name, cust.industry AS industry,
                   cust.scale AS scale, cust.financial_health AS financial_health,
                   cust.risk_score AS risk_score
            ORDER BY cust.risk_score DESC
        """
        customers_data = self.neo4j.execute_read(customers_query, {"node_id": int(node_id)})
        customers = []
        for c in customers_data:
            customers.append(
                CompanyNode(
                    id=str(c["id"]),
                    name=c["name"],
                    industry=c["industry"],
                    scale=float(c["scale"]) if c["scale"] is not None else 0.0,
                    financial_health=float(c["financial_health"]) if c["financial_health"] is not None else 0.5,
                    risk_score=float(c["risk_score"]) if c["risk_score"] is not None else 0.0,
                )
            )

        return CompanyDetail(
            node=node,
            suppliers=suppliers,
            customers=customers,
            in_degree=len(suppliers),
            out_degree=len(customers),
        )

    def get_neighbors(
        self,
        node_id: str,
        direction: str = "both",
        depth: int = 1,
    ) -> GraphData:
        depth = min(depth, settings.max_propagation_depth)

        if direction == "upstream":
            pattern = "<-[:SUPPLIES*1..{depth}]".format(depth=depth)
        elif direction == "downstream":
            pattern = "-[:SUPPLIES*1..{depth}]->".format(depth=depth)
        else:
            pattern = "-[:SUPPLIES*1..{depth}]-".format(depth=depth)

        query = f"""
            MATCH path = (c:Company){pattern}(related:Company)
            WHERE id(c) = $node_id
            WITH DISTINCT related
            RETURN id(related) AS id, related.name AS name, related.industry AS industry,
                   related.scale AS scale, related.financial_health AS financial_health,
                   related.risk_score AS risk_score, related.location AS location
        """

        nodes_data = self.neo4j.execute_read(query, {"node_id": int(node_id)})

        node_ids = [node_id] + [str(n["id"]) for n in nodes_data]

        nodes = []
        for n in nodes_data:
            nodes.append(
                CompanyNode(
                    id=str(n["id"]),
                    name=n["name"],
                    industry=n["industry"],
                    scale=float(n["scale"]) if n["scale"] is not None else 0.0,
                    financial_health=float(n["financial_health"]) if n["financial_health"] is not None else 0.5,
                    risk_score=float(n["risk_score"]) if n["risk_score"] is not None else 0.0,
                    location=n.get("location"),
                )
            )

        center_query = """
            MATCH (c:Company)
            WHERE id(c) = $node_id
            RETURN id(c) AS id, c.name AS name, c.industry AS industry,
                   c.scale AS scale, c.financial_health AS financial_health,
                   c.risk_score AS risk_score, c.location AS location
        """
        center_data = self.neo4j.execute_read(center_query, {"node_id": int(node_id)})
        if center_data:
            n = center_data[0]
            center_node = CompanyNode(
                id=str(n["id"]),
                name=n["name"],
                industry=n["industry"],
                scale=float(n["scale"]) if n["scale"] is not None else 0.0,
                financial_health=float(n["financial_health"]) if n["financial_health"] is not None else 0.5,
                risk_score=float(n["risk_score"]) if n["risk_score"] is not None else 0.0,
                location=n.get("location"),
            )
            nodes.insert(0, center_node)

        edge_query = """
            MATCH (a:Company)-[r:SUPPLIES]->(b:Company)
            WHERE id(a) IN $node_ids AND id(b) IN $node_ids
            RETURN id(a) AS source, id(b) AS target, r.weight AS weight,
                   r.reliability AS reliability, r.product_type AS product_type
        """

        edges_data = self.neo4j.execute_read(edge_query, {"node_ids": [int(nid) for nid in node_ids]})

        edges = []
        for e in edges_data:
            edges.append(
                SupplyEdge(
                    source=str(e["source"]),
                    target=str(e["target"]),
                    weight=float(e["weight"]) if e["weight"] is not None else 0.5,
                    reliability=float(e["reliability"]) if e["reliability"] is not None else 0.8,
                    product_type=e.get("product_type"),
                )
            )

        return GraphData(
            nodes=nodes,
            edges=edges,
            total_nodes=len(nodes),
            total_edges=len(edges),
        )

    def get_industries(self) -> List[str]:
        query = """
            MATCH (c:Company)
            RETURN DISTINCT c.industry AS industry
            ORDER BY industry
        """
        result = self.neo4j.execute_read(query)
        return [r["industry"] for r in result if r["industry"]]

    def get_nodes_by_industry(self, industry: str) -> List[CompanyNode]:
        query = """
            MATCH (c:Company)
            WHERE c.industry = $industry
            RETURN id(c) AS id, c.name AS name, c.industry AS industry,
                   c.scale AS scale, c.financial_health AS financial_health,
                   c.risk_score AS risk_score, c.location AS location
            ORDER BY c.risk_score DESC
        """
        result = self.neo4j.execute_read(query, {"industry": industry})

        nodes = []
        for n in result:
            nodes.append(
                CompanyNode(
                    id=str(n["id"]),
                    name=n["name"],
                    industry=n["industry"],
                    scale=float(n["scale"]) if n["scale"] is not None else 0.0,
                    financial_health=float(n["financial_health"]) if n["financial_health"] is not None else 0.5,
                    risk_score=float(n["risk_score"]) if n["risk_score"] is not None else 0.0,
                    location=n.get("location"),
                )
            )
        return nodes

    def get_node_metrics(self, node_id: str) -> Optional[NodeMetrics]:
        degree_query = """
            MATCH (c:Company)
            WHERE id(c) = $node_id
            OPTIONAL MATCH (c)<-[:SUPPLIES]-(s)
            OPTIONAL MATCH (c)-[:SUPPLIES]->(cust)
            RETURN id(c) AS id, count(DISTINCT s) AS in_degree, count(DISTINCT cust) AS out_degree
        """

        result = self.neo4j.execute_read(degree_query, {"node_id": int(node_id)})
        if not result:
            return None

        r = result[0]
        in_degree = r["in_degree"]
        out_degree = r["out_degree"]

        try:
            pagerank_query = """
                CALL gds.pageRank.stream({
                    nodeProjection: 'Company',
                    relationshipProjection: {
                        SUPPLIES: {
                            type: 'SUPPLIES',
                            orientation: 'NATURAL'
                        }
                    },
                    maxIterations: 20,
                    dampingFactor: 0.85
                })
                YIELD nodeId, score
                WHERE nodeId = $node_id
                RETURN score AS pagerank
            """
            pr_result = self.neo4j.execute_read(pagerank_query, {"node_id": int(node_id)})
            pagerank = pr_result[0]["pagerank"] if pr_result else None
        except Exception:
            pagerank = None

        try:
            betweenness_query = """
                CALL gds.betweenness.stream({
                    nodeProjection: 'Company',
                    relationshipProjection: {
                        SUPPLIES: {
                            type: 'SUPPLIES',
                            orientation: 'UNDIRECTED'
                        }
                    }
                })
                YIELD nodeId, score
                WHERE nodeId = $node_id
                RETURN score AS betweenness
            """
            bt_result = self.neo4j.execute_read(betweenness_query, {"node_id": int(node_id)})
            betweenness = bt_result[0]["betweenness"] if bt_result else None
        except Exception:
            betweenness = None

        return NodeMetrics(
            node_id=node_id,
            in_degree=in_degree,
            out_degree=out_degree,
            total_degree=in_degree + out_degree,
            betweenness_centrality=betweenness,
            pagerank=pagerank,
        )

    def get_top_risk_nodes(self, limit: int = 20) -> List[CompanyNode]:
        query = """
            MATCH (c:Company)
            RETURN id(c) AS id, c.name AS name, c.industry AS industry,
                   c.scale AS scale, c.financial_health AS financial_health,
                   c.risk_score AS risk_score, c.location AS location
            ORDER BY c.risk_score DESC
            LIMIT $limit
        """
        result = self.neo4j.execute_read(query, {"limit": limit})

        nodes = []
        for n in result:
            nodes.append(
                CompanyNode(
                    id=str(n["id"]),
                    name=n["name"],
                    industry=n["industry"],
                    scale=float(n["scale"]) if n["scale"] is not None else 0.0,
                    financial_health=float(n["financial_health"]) if n["financial_health"] is not None else 0.5,
                    risk_score=float(n["risk_score"]) if n["risk_score"] is not None else 0.0,
                    location=n.get("location"),
                )
            )
        return nodes


def get_graph_service() -> GraphService:
    return GraphService()
