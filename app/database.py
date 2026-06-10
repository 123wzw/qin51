from typing import Optional, Dict, Any, List
from contextlib import contextmanager

from neo4j import GraphDatabase, Driver, Session, Record

from .config import settings


class Neo4jManager:
    _instance: Optional["Neo4jManager"] = None
    _driver: Optional[Driver] = None

    def __new__(cls) -> "Neo4jManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._connect()
        return cls._instance

    def _connect(self) -> None:
        self._driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
            database=settings.neo4j_database,
            max_connection_pool_size=settings.neo4j_max_connection_pool_size,
        )

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            self._connect()
        return self._driver

    @contextmanager
    def get_session(self) -> Session:
        session = self.driver.session()
        try:
            yield session
        finally:
            session.close()

    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Record]:
        with self.get_session() as session:
            result = session.run(query, parameters or {})
            return list(result)

    def execute_read(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        with self.get_session() as session:
            result = session.run(query, parameters or {})
            return [dict(record) for record in result]

    def execute_write(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        with self.get_session() as session:
            result = session.run(query, parameters or {})
            return [dict(record) for record in result]

    def verify_connectivity(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False


def get_neo4j_manager() -> Neo4jManager:
    return Neo4jManager()
