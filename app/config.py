import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "供应链风险图谱后端服务"
    app_version: str = "1.0.0"
    debug: bool = False

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "password"
    neo4j_database: str = "neo4j"
    neo4j_max_connection_pool_size: int = 10

    gnn_model_path: str = "../gnn_model/checkpoints/best_model.pt"
    gnn_device: str = "cpu"
    gnn_use_torchserve: bool = False
    torchserve_url: str = "http://localhost:8080/predictions/risk_model"

    gnn_use_optimized_inference: bool = True
    gnn_use_subgraph_sampling: bool = True
    gnn_use_quantization: bool = True
    gnn_subgraph_hops: int = 3
    gnn_cache_size: int = 1024

    graph_sync_enabled: bool = True
    graph_sync_interval_seconds: int = 300
    graph_sync_state_file: str = "./graph_sync_state.json"

    cors_origins: list[str] = ["*"]

    max_graph_nodes: int = 100000
    max_propagation_depth: int = 5
    max_stress_sources: int = 5000
    max_parallel_sources_per_batch: int = 32
    max_cascade_new_failures_per_round: int = 500
    memory_monitor_enabled: bool = False

    use_mock_data: bool = True
    mock_num_nodes: int = 50
    mock_num_edges: int = 150
    mock_num_industries: int = 5


settings = Settings()
