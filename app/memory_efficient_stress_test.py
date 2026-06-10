import gc
import time
import logging
import tracemalloc
from typing import Dict, List, Optional, Any, Tuple, Callable
from dataclasses import dataclass
from collections import deque

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    timestamp: float
    current_mb: float
    peak_mb: float
    description: str = ""


class MemoryMonitor:
    def __init__(self, enabled: bool = True, log_interval_sec: float = 5.0):
        self.enabled = enabled
        self.log_interval = log_interval_sec
        self.snapshots: List[MemorySnapshot] = []
        self._last_log_time: float = 0
        self._peak_mb: float = 0.0
        self._started = False

    def start(self) -> None:
        if not self.enabled:
            return
        try:
            tracemalloc.start()
            self._started = True
            self._take_snapshot("monitor_start")
        except Exception as e:
            logger.warning(f"Memory monitor start failed: {e}")
            self.enabled = False

    def stop(self) -> None:
        if not self.enabled or not self._started:
            return
        try:
            tracemalloc.stop()
            self._started = False
        except Exception:
            pass

    def _get_current_mb(self) -> float:
        try:
            current, peak = tracemalloc.get_traced_memory()
            self._peak_mb = max(self._peak_mb, peak / (1024 * 1024))
            return current / (1024 * 1024)
        except Exception:
            return 0.0

    def _take_snapshot(self, description: str = "") -> None:
        if not self.enabled:
            return
        snap = MemorySnapshot(
            timestamp=time.time(),
            current_mb=self._get_current_mb(),
            peak_mb=self._peak_mb,
            description=description,
        )
        self.snapshots.append(snap)
        if len(self.snapshots) > 200:
            self.snapshots = self.snapshots[-100:]

    def check_and_log(self, description: str = "", force: bool = False) -> None:
        if not self.enabled:
            return
        now = time.time()
        if force or (now - self._last_log_time >= self.log_interval):
            self._take_snapshot(description)
            self._last_log_time = now
            snap = self.snapshots[-1]
            logger.info(
                f"[Memory] {description} | current={snap.current_mb:.1f}MB | "
                f"peak={snap.peak_mb:.1f}MB"
            )

    def collect_garbage(self, description: str = "") -> float:
        gc.collect()
        freed_mb = 0.0
        if self.enabled:
            before = self._get_current_mb()
            gc.collect()
            after = self._get_current_mb()
            freed_mb = max(0.0, before - after)
            self._take_snapshot(f"gc:{description}")
            if freed_mb > 10:
                logger.info(f"[GC] {description}: freed ~{freed_mb:.1f}MB")
        else:
            gc.collect()
        return freed_mb

    def get_summary(self) -> Dict[str, Any]:
        if not self.snapshots:
            return {}
        first = self.snapshots[0]
        last = self.snapshots[-1]
        return {
            "peak_mb": round(self._peak_mb, 2),
            "current_mb": round(last.current_mb, 2),
            "delta_mb": round(last.current_mb - first.current_mb, 2),
            "snapshot_count": len(self.snapshots),
            "snapshots": [
                {
                    "t": round(s.timestamp - first.timestamp, 1),
                    "mb": round(s.current_mb, 1),
                    "desc": s.description,
                }
                for s in self.snapshots[:: max(1, len(self.snapshots) // 20)]
            ],
        }


def sparse_risk_scores_to_dict(
    scores: np.ndarray,
    id_mapper: Callable[[int], Optional[str]],
    threshold: float = 0.005,
    max_items: int = 200000,
) -> Dict[str, float]:
    """Convert numpy risk scores to dict, only keeping meaningful values.

    This is critical for memory efficiency with large graphs. Instead of
    creating a dict with 100k+ entries (each with overhead), we only keep
    scores above threshold.
    """
    indices = np.where(scores > threshold)[0]
    if len(indices) > max_items:
        top_k = np.argsort(-scores[indices])[:max_items]
        indices = indices[top_k]

    result: Dict[str, float] = {}
    for idx in indices:
        node_id = id_mapper(int(idx))
        if node_id is not None:
            result[node_id] = float(scores[idx])
    return result


def chunked_iterable(iterable, chunk_size: int):
    """Yield successive n-sized chunks from iterable."""
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) >= chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


class StreamingRiskAggregator:
    """Memory-efficient aggregator for multi-source risk predictions.

    Instead of materializing full N x N intermediate matrices, uses
    incremental aggregation with numpy arrays and periodic garbage collection.
    """

    def __init__(
        self,
        num_nodes: int,
        id_to_node_map: Dict[int, str],
        max_source_batch_size: int = 32,
        memory_monitor: Optional[MemoryMonitor] = None,
    ):
        self.num_nodes = num_nodes
        self.id_to_node_map = id_to_node_map
        self.max_source_batch_size = max_source_batch_size
        self.mem = memory_monitor or MemoryMonitor(enabled=False)

        self._aggregate_scores = np.zeros(num_nodes, dtype=np.float32)
        self._high_risk_buffer: List[Tuple[int, float]] = []
        self._processed_count = 0

    def add_batch_prediction(
        self,
        batch_scores: np.ndarray,
        batch_weight: float = 1.0,
    ) -> None:
        if batch_weight <= 0:
            return
        if batch_weight == 1.0:
            np.maximum(self._aggregate_scores, batch_scores, out=self._aggregate_scores)
        else:
            np.maximum(
                self._aggregate_scores,
                batch_scores * batch_weight,
                out=self._aggregate_scores,
            )
        self._processed_count += 1
        if self._processed_count % self.max_source_batch_size == 0:
            self.mem.collect_garbage(f"after_batch_{self._processed_count}")

    def add_single_source(
        self,
        predict_fn: Callable[[List[int], List[float]], np.ndarray],
        source_idx: int,
        intensity: float,
    ) -> None:
        scores = predict_fn([source_idx], [intensity])
        self.add_batch_prediction(scores, batch_weight=1.0)
        del scores

    def finalize(
        self,
        min_score_threshold: float = 0.01,
    ) -> Dict[str, Any]:
        final_scores = self._aggregate_scores

        high_indices = np.where(final_scores > min_score_threshold)[0]
        order = np.argsort(-final_scores[high_indices])
        ordered_indices = high_indices[order]

        high_risk_nodes: List[Dict[str, Any]] = []
        for idx in ordered_indices[:1000]:
            real_idx = int(idx)
            high_risk_nodes.append(
                {
                    "node_id": self.id_to_node_map.get(real_idx, str(real_idx)),
                    "risk_score": float(final_scores[real_idx]),
                }
            )

        high_count = int(np.sum(final_scores > 0.5))
        medium_count = int(np.sum((final_scores > 0.2) & (final_scores <= 0.5)))
        low_count = int(np.sum((final_scores > 0.01) & (final_scores <= 0.2)))
        none_count = int(self.num_nodes - high_count - medium_count - low_count)

        def mapper(i: int) -> Optional[str]:
            return self.id_to_node_map.get(i)

        risk_scores_dict = sparse_risk_scores_to_dict(
            final_scores, mapper, threshold=0.005
        )

        avg_risk = float(np.mean(final_scores))
        max_risk = float(np.max(final_scores))

        result = {
            "risk_scores": risk_scores_dict,
            "high_risk_nodes": high_risk_nodes,
            "max_risk": max_risk,
            "average_risk": avg_risk,
            "risk_distribution": {
                "high": high_count,
                "medium": medium_count,
                "low": low_count,
                "none": none_count,
            },
            "total_nodes": self.num_nodes,
            "sources_processed": self._processed_count,
        }

        self.cleanup()
        return result

    def cleanup(self) -> None:
        del self._aggregate_scores
        self._high_risk_buffer.clear()
        self.mem.collect_garbage("aggregator_cleanup")


def run_streaming_stress_test(
    source_indices: List[int],
    source_intensities: List[float],
    predict_single_fn: Callable[[List[int], List[float]], np.ndarray],
    num_nodes: int,
    id_to_node_map: Dict[int, str],
    max_parallel_sources: int = 64,
    max_total_sources: int = 5000,
    memory_monitor: Optional[MemoryMonitor] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, Any]:
    """Run stress test in streaming mode to avoid OOM.

    Args:
        source_indices: List of risk source node indices
        source_intensities: List of intensities for each source
        predict_single_fn: Function that predicts scores for a batch of sources
        num_nodes: Total number of nodes in graph
        id_to_node_map: Mapping from internal index to external node ID
        max_parallel_sources: Max sources to predict in one call
        max_total_sources: Hard limit on total sources to process
        memory_monitor: Optional memory monitor
        progress_callback: Optional callback(processed, total) for progress
    """
    mem = memory_monitor or MemoryMonitor(enabled=logger.level <= logging.DEBUG)

    if len(source_indices) > max_total_sources:
        logger.warning(
            f"Truncating sources from {len(source_indices)} to {max_total_sources} "
            f"to prevent OOM"
        )
        total_intensity = sum(source_intensities) if source_intensities else 0.0
        scaling = total_intensity / (max_total_sources * 1.0) if total_intensity > 0 else 1.0
        rng = np.random.RandomState(42)
        selected = rng.choice(
            len(source_indices),
            size=max_total_sources,
            replace=False,
            p=(
                np.array(source_intensities) / sum(source_intensities)
                if sum(source_intensities) > 0
                else None
            ),
        ).tolist()
        source_indices = [source_indices[i] for i in selected]
        source_intensities = [
            min(1.0, source_intensities[i] / max(1e-9, scaling))
            for i in selected
        ]

    total = len(source_indices)
    logger.info(f"Streaming stress test: {total} risk sources, batch={max_parallel_sources}")

    aggregator = StreamingRiskAggregator(
        num_nodes=num_nodes,
        id_to_node_map=id_to_node_map,
        max_source_batch_size=max_parallel_sources,
        memory_monitor=mem,
    )

    mem.start()

    try:
        for batch_idx, batch in enumerate(
            chunked_iterable(
                zip(source_indices, source_intensities), max_parallel_sources
            )
        ):
            batch_sources = [s for s, _ in batch]
            batch_intensities = [i for _, i in batch]

            mem.check_and_log(f"batch_{batch_idx}_start")

            scores = predict_single_fn(batch_sources, batch_intensities)
            aggregator.add_batch_prediction(scores, batch_weight=1.0)

            del scores
            processed = min((batch_idx + 1) * max_parallel_sources, total)
            if progress_callback:
                progress_callback(processed, total)

            if (batch_idx + 1) % 4 == 0:
                mem.collect_garbage(f"batch_{batch_idx}_end")

        mem.check_and_log("finalize_start", force=True)
        result = aggregator.finalize()
        mem.check_and_log("finalize_end", force=True)

        mem_summary = mem.get_summary()
        if mem_summary:
            result["memory_profile"] = mem_summary
            logger.info(
                f"Stress test memory: peak={mem_summary.get('peak_mb')}MB, "
                f"delta={mem_summary.get('delta_mb')}MB"
            )

        return result

    finally:
        mem.stop()


def run_cascade_simulation_memory_safe(
    initial_failures: List[int],
    predict_single_fn: Callable[[List[int], List[float]], np.ndarray],
    num_nodes: int,
    id_to_node_map: Dict[int, str],
    failure_threshold: float = 0.5,
    max_rounds: int = 10,
    max_new_failures_per_round: int = 500,
) -> Dict[str, Any]:
    """Memory-safe cascade failure simulation.

    Critical optimization: instead of running full re-prediction with all
    accumulated failures (OOM risk), only run incremental prediction with
    NEW failures from last round and merge with previous scores.
    """
    mem = MemoryMonitor(enabled=logger.level <= logging.DEBUG)
    mem.start()

    failed_set: set = set(initial_failures)
    current_new_failures: List[int] = list(initial_failures)
    all_scores = np.zeros(num_nodes, dtype=np.float32)

    for idx in initial_failures:
        all_scores[idx] = 1.0

    cascade_rounds = []

    try:
        for round_num in range(1, max_rounds + 1):
            mem.check_and_log(f"cascade_round_{round_num}_start")

            if not current_new_failures:
                break

            intensities = [1.0] * len(current_new_failures)
            round_scores = predict_single_fn(current_new_failures, intensities)

            np.maximum(all_scores, round_scores, out=all_scores)
            del round_scores

            new_failed: List[int] = []
            above_threshold = np.where(all_scores >= failure_threshold)[0]

            for idx in above_threshold:
                idx_int = int(idx)
                if idx_int not in failed_set:
                    new_failed.append(idx_int)
                    failed_set.add(idx_int)

                if len(new_failed) >= max_new_failures_per_round:
                    break

            round_info = {
                "round": round_num,
                "new_failures": len(new_failed),
                "total_failed": len(failed_set),
                "trigger_sources": len(current_new_failures),
                "avg_risk": float(np.mean(all_scores)),
                "max_risk": float(np.max(all_scores)),
            }
            cascade_rounds.append(round_info)
            logger.info(
                f"Cascade round {round_num}: {len(new_failed)} new failures, "
                f"total={len(failed_set)}"
            )

            current_new_failures = new_failed
            mem.collect_garbage(f"cascade_round_{round_num}_end")

            if len(new_failed) == 0:
                break

        mapper = lambda i: id_to_node_map.get(i)
        risk_scores_dict = sparse_risk_scores_to_dict(
            all_scores, mapper, threshold=0.005
        )

        def _dist(s):
            return {
                "high": int(np.sum(s > 0.5)),
                "medium": int(np.sum((s > 0.2) & (s <= 0.5))),
                "low": int(np.sum((s > 0.01) & (s <= 0.2))),
                "none": int(num_nodes - np.sum(s > 0.01)),
            }

        result = {
            "initial_failures": [id_to_node_map.get(i, str(i)) for i in initial_failures],
            "threshold": failure_threshold,
            "total_rounds": len(cascade_rounds),
            "total_failed_nodes": len(failed_set),
            "all_failed_node_ids": [id_to_node_map.get(i, str(i)) for i in list(failed_set)[:5000]],
            "cascade_rounds": cascade_rounds,
            "cascade_occurred": len(cascade_rounds) > 1,
            "risk_scores": risk_scores_dict,
            "risk_distribution": _dist(all_scores),
            "max_risk": float(np.max(all_scores)),
            "average_risk": float(np.mean(all_scores)),
        }

        mem_summary = mem.get_summary()
        if mem_summary:
            result["memory_profile"] = mem_summary

        return result

    finally:
        del all_scores
        mem.collect_garbage("cascade_final")
        mem.stop()
