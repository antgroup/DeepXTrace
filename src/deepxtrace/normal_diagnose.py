#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Semantic diagnosis for DeepEP normal-mode probes.

The public interface stays small while three private layers do the work:
counter preprocessing, matrix localization, and cross-probe correlation.
Normal probes intentionally do not reuse the low-latency wait-matrix
heuristic because they measure completion samples and Notify arrival skew.
"""

import math
import os
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


_ROBUST_Z = 3.5
_MIN_DENSE_AXIS_SAMPLES = 3
_MIN_GATEWAY_AXIS_SAMPLES = 2
_MIN_PEER_SAMPLES = 2

_NOTIFY_PROBES = frozenset({
    "notify_dispatch",
    "cached_notify_dispatch",
    "cached_notify_combine",
})
_COMPLETION_TOPOLOGY = {
    "dispatch_final": "dense",
    "dispatch_rdma_recv": "gateway",
    "combine_logical_recv": "dense",
}


@dataclass(frozen=True)
class NormalDiagnoseConfig:
    """User-facing normal diagnosis policy."""

    notify_duration_ratio: float = 0.25
    axis_slowdown_ratio: float = 1.25
    point_slowdown_ratio: float = 2.0
    history_min_windows: int = 3
    history_windows: int = 16
    global_slowdown_ratio: float = 1.3

    def __post_init__(self) -> None:
        if not 0 < self.notify_duration_ratio < 1:
            raise ValueError("notify_duration_ratio must be in (0, 1)")
        if (self.axis_slowdown_ratio <= 1 or
                self.point_slowdown_ratio <= 1 or
                self.global_slowdown_ratio <= 1):
            raise ValueError("slowdown ratios must be greater than one")
        if self.history_min_windows < 1:
            raise ValueError("history_min_windows must be positive")
        if self.history_windows < self.history_min_windows:
            raise ValueError(
                "history_windows must be at least history_min_windows")

    @classmethod
    def from_env(cls) -> "NormalDiagnoseConfig":
        """Read the small supported configuration surface from the environment."""

        def number(name: str, default: float) -> float:
            return float(os.getenv(name, str(default)))

        def integer(name: str, default: int) -> int:
            return int(os.getenv(name, str(default)))

        return cls(
            notify_duration_ratio=number(
                "DEEPEP_DIAGNOSE_NOTIFY_DURATION_RATIO", 0.25),
            axis_slowdown_ratio=number(
                "DEEPEP_DIAGNOSE_NORMAL_AXIS_SLOWDOWN_RATIO", 1.25),
            point_slowdown_ratio=number(
                "DEEPEP_DIAGNOSE_NORMAL_POINT_SLOWDOWN_RATIO", 2.0),
            history_min_windows=integer(
                "DEEPEP_DIAGNOSE_NORMAL_HISTORY_MIN_WINDOWS", 3),
            history_windows=integer(
                "DEEPEP_DIAGNOSE_NORMAL_HISTORY_WINDOWS", 16),
            global_slowdown_ratio=number(
                "DEEPEP_DIAGNOSE_NORMAL_GLOBAL_SLOWDOWN_RATIO", 1.3),
        )


@dataclass(frozen=True)
class _NotifyMetrics:
    duration: np.ndarray
    counts: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class _CompletionMetrics:
    latency: np.ndarray
    tokens_per_sample: np.ndarray
    valid: np.ndarray


def _robust_scores(values: np.ndarray) -> np.ndarray:
    """Return one-sided median/MAD scores with a stable zero-MAD fallback."""
    if values.size == 0:
        return np.empty(0, dtype=np.float64)
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = max(1.4826 * mad, abs(center) * 1e-9, 1e-12)
    return (values - center) / scale


def _summary(values: np.ndarray) -> Dict[str, float]:
    if values.size == 0:
        return {"median": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


class _ProbePreprocessor:
    """Validate cumulative deltas and derive comparable per-window metrics."""

    @staticmethod
    def notify(
            duration_sum_ns: np.ndarray,
            count: np.ndarray) -> _NotifyMetrics:
        duration_sum = np.asarray(duration_sum_ns, dtype=np.float64).reshape(-1)
        counts = np.asarray(count, dtype=np.float64).reshape(-1)
        if duration_sum.shape != counts.shape:
            raise ValueError("notify duration and count shapes differ")
        valid = (
            np.isfinite(duration_sum) & np.isfinite(counts) &
            (duration_sum >= 0) & (counts > 0))
        duration = np.divide(
            duration_sum, counts,
            out=np.zeros_like(duration_sum), where=valid)
        return _NotifyMetrics(duration, counts, valid)

    @staticmethod
    def completion(
            cost_sum: np.ndarray,
            sample_count: np.ndarray,
            token_count: np.ndarray) -> _CompletionMetrics:
        arrays = tuple(
            np.asarray(value, dtype=np.float64)
            for value in (cost_sum, sample_count, token_count))
        if any(value.ndim != 2 for value in arrays):
            raise ValueError("normal completion inputs must be 2D matrices")
        if arrays[0].shape != arrays[1].shape or \
                arrays[0].shape != arrays[2].shape:
            raise ValueError("normal completion matrix shapes differ")

        cost, samples, tokens = arrays
        counters_ok = (
            np.isfinite(cost) & np.isfinite(samples) & np.isfinite(tokens) &
            (cost >= 0) & (samples >= 0) & (tokens >= 0))
        valid = counters_ok & (cost > 0) & (samples > 0) & (tokens > 0)
        latency = np.divide(
            cost, samples, out=np.zeros_like(cost), where=valid)
        tokens_per_sample = np.divide(
            tokens, samples, out=np.zeros_like(tokens), where=valid)
        return _CompletionMetrics(
            latency=latency,
            tokens_per_sample=tokens_per_sample,
            valid=valid,
        )


class _MatrixDiagnoser:
    """Find local structure in one window and global change across windows."""

    def __init__(
            self,
            config: NormalDiagnoseConfig,
            node_ids: Optional[Sequence[int]] = None) -> None:
        self._config = config
        self._node_ids = (
            np.asarray(node_ids, dtype=np.int64).reshape(-1)
            if node_ids is not None else None)
        self._global_history: Dict[str, Deque[float]] = {}

    def diagnose(
            self,
            probe: str,
            metrics: _CompletionMetrics,
            gateway: bool) -> Dict[str, Any]:
        valid = metrics.valid
        valid_count = int(np.count_nonzero(valid))
        kind = "gateway_completion" if gateway else "dense_completion"

        if valid_count < _MIN_PEER_SAMPLES:
            return {
                "kind": kind,
                "probe": probe,
                "status": "insufficient_data",
                "anomalies": self._empty_anomalies(gateway),
                "metrics": self._metric_summary(metrics),
            }

        # 根据当前窗口构造同类路径参考值。存在节点拓扑时，dense 探针使用
        # 各 src-node/dst-node 分块的中位数；稀疏 gateway 探针则使用所有
        # 有效边的中位数。
        expected = self._local_expected(metrics, gateway)

        # 使用拓扑参考矩阵的中位数作为跨窗口的统一尺度。dense 矩阵中的
        # 每个 cell 已被替换为所在 block 的中位数，因此严重的单个 row、
        # column 或 point 不会再推动全局历史标量；真正的分区级整体慢化
        # 仍会改变这个值。gateway 的 expected 本身就是有效边的中位数。
        global_latency = float(np.median(expected[valid]))

        # 将乘法形式的慢化比例转换为可加的对数效应，便于后续从残差中依次
        # 分离窗口公共效应、source row、destination column 和单点效应。
        residual = np.zeros_like(metrics.latency)
        residual[valid] = np.log(
            np.maximum(metrics.latency[valid], 1e-12) /
            np.maximum(expected[valid], 1e-12))

        # 这里只表示当前窗口内部的公共效应，用来为下面的空间分解做中心化；
        # 它不是 _diagnose_global() 根据历史窗口判断的全局慢化。
        window_center_effect = float(np.median(residual[valid]))

        # 先把共享残差归因到 source row，再从剩余残差中归因到 destination
        # column。只有同时超过慢化比例阈值和稳健离群阈值的效应才会报告。
        row_effect, row_valid, column_effect, column_valid = (
            self._axis_effects(
                residual,
                valid,
                window_center_effect,
                (_MIN_GATEWAY_AXIS_SAMPLES
                 if gateway else _MIN_DENSE_AXIS_SAMPLES)))
        rows = self._axis_anomalies(row_effect, row_valid)
        columns = self._axis_anomalies(column_effect, column_valid)

        # 去除公共、row 和 column 效应后剩余的部分，才是 point/edge 异常
        # 候选。已经属于异常 row 或 column 的点会被抑制，避免重复证据。
        points = self._point_anomalies(
            residual, valid, window_center_effect,
            row_effect, column_effect, rows, columns)

        # dense 探针还可以定位变慢的节点间 block；gateway 探针是稀疏拓扑，
        # 因此跳过 dense block 分析。
        blocks = [] if gateway else self._block_anomalies(metrics)

        # 历史全局诊断与当前窗口的空间分解相互独立：这里将该探针当前窗口的
        # 拓扑聚合尺度，与它自身最近的正常窗口历史进行比较。
        global_anomaly = self._diagnose_global(probe, global_latency)

        # 将内部 tuple 转换为调用方使用的稳定结果字段：dense 使用
        # rows/columns/points，gateway 使用 gateways/edges。
        anomalies = self._anomalies(
            gateway, global_anomaly, rows, columns, points, blocks)
        has_anomaly = bool(
            global_anomaly or rows or columns or points or blocks)

        # 只从完全正常的窗口学习历史。出现任意异常时冻结历史，避免持续故障
        # 逐渐被吸收到基线中并被误认为正常。
        if not has_anomaly:
            self._global_history.setdefault(
                probe,
                deque(maxlen=self._config.history_windows)).append(
                    global_latency)
        return {
            "kind": kind,
            "probe": probe,
            "status": "anomaly" if has_anomaly else "ok",
            "anomalies": anomalies,
            "metrics": self._metric_summary(metrics),
        }

    @staticmethod
    def _empty_anomalies(gateway: bool) -> Dict[str, Any]:
        if gateway:
            return {
                "global": None,
                "source_gateways": [],
                "destination_gateways": [],
                "edges": [],
            }
        return {
            "global": None,
            "source_rows": [],
            "destination_columns": [],
            "points": [],
            "blocks": [],
        }

    def _dense_node_ids(
            self, metrics: _CompletionMetrics) -> Optional[np.ndarray]:
        if self._node_ids is None:
            return None
        rows, columns = metrics.latency.shape
        if rows != columns or self._node_ids.size != rows:
            raise ValueError(
                "node_ids must match both dense completion dimensions")
        return self._node_ids

    def _local_expected(
            self,
            metrics: _CompletionMetrics,
            gateway: bool) -> np.ndarray:
        """Use each node block's median so intra/inter paths stay comparable."""
        expected = np.zeros_like(metrics.latency)
        valid = metrics.valid
        expected[valid] = float(np.median(metrics.latency[valid]))
        node_ids = None if gateway else self._dense_node_ids(metrics)
        if node_ids is None:
            return expected

        for src_node in np.unique(node_ids):
            src = node_ids == src_node
            for dst_node in np.unique(node_ids):
                dst = node_ids == dst_node
                block = src[:, None] & dst[None, :] & valid
                if np.any(block):
                    expected[block] = float(
                        np.median(metrics.latency[block]))
        return expected

    def _block_anomalies(
            self,
            metrics: _CompletionMetrics,
    ) -> List[Tuple[int, int, float]]:
        node_ids = self._dense_node_ids(metrics)
        if node_ids is None:
            return []

        medians: Dict[Tuple[int, int], float] = {}
        for src_node in np.unique(node_ids):
            src = node_ids == src_node
            for dst_node in np.unique(node_ids):
                dst = node_ids == dst_node
                block = src[:, None] & dst[None, :] & metrics.valid
                if np.count_nonzero(block) >= _MIN_PEER_SAMPLES:
                    medians[(int(src_node), int(dst_node))] = float(
                        np.median(metrics.latency[block]))

        anomalies = []
        for (src_node, dst_node), current in medians.items():
            is_intra_node = src_node == dst_node
            peers = [
                value
                for (peer_src, peer_dst), value in medians.items()
                if (peer_src, peer_dst) != (src_node, dst_node) and
                (peer_src == peer_dst) == is_intra_node
            ]
            if not peers:
                continue
            ratio = current / float(np.median(peers))
            if ratio >= self._config.axis_slowdown_ratio:
                anomalies.append((src_node, dst_node, float(ratio)))
        return anomalies

    def _diagnose_global(
            self,
            probe: str,
            current: float,
    ) -> Optional[Dict[str, float]]:
        """Compare one topology-aggregated scalar with its short history."""
        history = self._global_history.setdefault(
            probe, deque(maxlen=self._config.history_windows))
        if len(history) >= self._config.history_min_windows:
            baseline = float(np.median(history))
            ratio = current / baseline
            if ratio >= self._config.global_slowdown_ratio:
                return {"slowdown_ratio": float(ratio)}
        return None

    @staticmethod
    def _axis_effects(
            residual: np.ndarray,
            valid: np.ndarray,
            global_effect: float,
            min_axis_samples: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows, columns = residual.shape
        row_effect = np.zeros(rows, dtype=np.float64)
        row_valid = np.zeros(rows, dtype=bool)
        for row in range(rows):
            values = residual[row, valid[row]]
            if values.size >= max(1, min(min_axis_samples, columns)):
                row_effect[row] = _MatrixDiagnoser._common_axis_effect(
                    values - global_effect, min_axis_samples)
                row_valid[row] = True

        column_effect = np.zeros(columns, dtype=np.float64)
        column_valid = np.zeros(columns, dtype=bool)
        for column in range(columns):
            mask = valid[:, column]
            values = residual[mask, column] - global_effect - row_effect[mask]
            if values.size >= max(1, min(min_axis_samples, rows)):
                column_effect[column] = _MatrixDiagnoser._common_axis_effect(
                    values, min_axis_samples)
                column_valid[column] = True
        return row_effect, row_valid, column_effect, column_valid

    @staticmethod
    def _common_axis_effect(
            values: np.ndarray,
            min_axis_samples: int,
    ) -> float:
        """Estimate a shared axis effect without promoting one sparse edge."""
        if min_axis_samples == 2 and values.size == 2:
            return float(np.min(values))
        return float(np.median(values))

    def _axis_anomalies(
            self,
            effects: np.ndarray,
            eligible: np.ndarray) -> List[Tuple[int, float]]:
        indices = np.flatnonzero(eligible)
        scores = _robust_scores(effects[indices])
        threshold = math.log(self._config.axis_slowdown_ratio)
        return [
            (int(index), float(math.exp(effects[index])))
            for index, score in zip(indices, scores)
            if effects[index] >= threshold and score >= _ROBUST_Z
        ]

    def _point_anomalies(
            self,
            residual: np.ndarray,
            valid: np.ndarray,
            global_effect: float,
            row_effect: np.ndarray,
            column_effect: np.ndarray,
            rows: List[Tuple[int, float]],
            columns: List[Tuple[int, float]],
    ) -> List[Tuple[int, int, float]]:
        effect = (
            residual - global_effect -
            row_effect[:, None] - column_effect[None, :])
        scores = np.zeros_like(effect)
        scores[valid] = _robust_scores(effect[valid])
        eligible = (
            valid &
            (effect >= math.log(self._config.point_slowdown_ratio)) &
            (scores >= _ROBUST_Z))
        anomalous_rows = {rank for rank, _ in rows}
        anomalous_columns = {rank for rank, _ in columns}
        return [
            (
                int(row),
                int(column),
                float(math.exp(effect[row, column])),
            )
            for row, column in np.argwhere(eligible)
            if row not in anomalous_rows and column not in anomalous_columns
        ]

    @staticmethod
    def _anomalies(
            gateway: bool,
            global_anomaly: Optional[Dict[str, float]],
            rows: List[Tuple[int, float]],
            columns: List[Tuple[int, float]],
            points: List[Tuple[int, int, float]],
            blocks: List[Tuple[int, int, float]],
    ) -> Dict[str, Any]:
        row_key = "source_gateways" if gateway else "source_rows"
        column_key = (
            "destination_gateways" if gateway else "destination_columns")
        point_key = "edges" if gateway else "points"
        return {
            "global": global_anomaly,
            row_key: [
                {"rank": rank, "slowdown_ratio": ratio}
                for rank, ratio in rows
            ],
            column_key: [
                {"rank": rank, "slowdown_ratio": ratio}
                for rank, ratio in columns
            ],
            point_key: [
                {
                    "src_rank": row,
                    "dst_rank": column,
                    "slowdown_ratio": ratio,
                }
                for row, column, ratio in points
            ],
            **({
                "blocks": [
                    {
                        "src_node": src_node,
                        "dst_node": dst_node,
                        "slowdown_ratio": ratio,
                    }
                    for src_node, dst_node, ratio in blocks
                ],
            } if not gateway else {}),
        }

    @staticmethod
    def _metric_summary(metrics: _CompletionMetrics) -> Dict[str, Any]:
        return {
            "latency_per_sample_cycles": _summary(
                metrics.latency[metrics.valid]),
            "tokens_per_sample": _summary(
                metrics.tokens_per_sample[metrics.valid]),
        }


class _IncidentClassifier:
    """Reduce independent probe facts to supported incident diagnoses.

    Notify probes describe independent timing skew.  A Notify anomaly becomes
    a pre-stage incident only when its downstream Completion probes are normal.
    """

    _NOTIFY_CONTEXT = {
        "notify_dispatch": (
            "forward", "dispatch",
            ("dispatch_final", "dispatch_rdma_recv")),
        "cached_notify_dispatch": (
            "backward", "dispatch",
            ("dispatch_final", "dispatch_rdma_recv")),
        "cached_notify_combine": (
            "mixed", "combine", ("combine_logical_recv",)),
    }

    @staticmethod
    def _ranks(result: Optional[Mapping[str, Any]], key: str) -> set:
        if not result:
            return set()
        return {
            int(item["rank"])
            for item in result.get("anomalies", {}).get(key, [])
        }

    @staticmethod
    def _pairs(result: Optional[Mapping[str, Any]], key: str) -> set:
        if not result:
            return set()
        return {
            (int(item["src_rank"]), int(item["dst_rank"]))
            for item in result.get("anomalies", {}).get(key, [])
        }

    @staticmethod
    def _blocks(result: Optional[Mapping[str, Any]]) -> set:
        if not result:
            return set()
        return {
            (int(item["src_node"]), int(item["dst_node"]))
            for item in result.get("anomalies", {}).get("blocks", [])
        }

    @staticmethod
    def _is_global(result: Optional[Mapping[str, Any]]) -> bool:
        return bool(result and result.get("anomalies", {}).get("global"))

    @classmethod
    def _implicated_ranks(
            cls, result: Optional[Mapping[str, Any]]) -> set:
        ranks = set()
        for key in (
                "source_rows", "destination_columns",
                "source_gateways", "destination_gateways"):
            ranks.update(cls._ranks(result, key))
        for key in ("points", "edges"):
            for src_rank, dst_rank in cls._pairs(result, key):
                ranks.update((src_rank, dst_rank))
        return ranks

    @classmethod
    def _local_scope(
            cls,
            dispatch: Optional[Mapping[str, Any]],
            combine: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        token_owner_ranks = (
            cls._ranks(dispatch, "source_rows") &
            cls._ranks(combine, "destination_columns"))
        expert_ranks = (
            cls._ranks(dispatch, "destination_columns") &
            cls._ranks(combine, "source_rows"))

        dispatch_points = cls._pairs(dispatch, "points")
        combine_points = cls._pairs(combine, "points")
        rank_pairs = sorted(
            (src_rank, dst_rank)
            for src_rank, dst_rank in dispatch_points
            if (dst_rank, src_rank) in combine_points)

        dispatch_blocks = cls._blocks(dispatch)
        combine_blocks = cls._blocks(combine)
        node_pairs = sorted(
            (src_node, dst_node)
            for src_node, dst_node in dispatch_blocks
            if (dst_node, src_node) in combine_blocks)

        scope: Dict[str, Any] = {}
        if token_owner_ranks:
            scope["token_owner_ranks"] = sorted(token_owner_ranks)
        if expert_ranks:
            scope["expert_ranks"] = sorted(expert_ranks)
        if rank_pairs:
            scope["rank_pairs"] = [
                {"src_rank": src_rank, "dst_rank": dst_rank}
                for src_rank, dst_rank in rank_pairs
            ]
        if node_pairs:
            scope["node_pairs"] = [
                {"node_a": node_a, "node_b": node_b}
                for node_a, node_b in node_pairs
            ]
        return scope

    @staticmethod
    def _scope_ranks(scope: Mapping[str, Any]) -> set:
        ranks = set(scope.get("token_owner_ranks", []))
        ranks.update(scope.get("expert_ranks", []))
        for pair in scope.get("rank_pairs", []):
            ranks.update((pair["src_rank"], pair["dst_rank"]))
        return ranks

    @staticmethod
    def _result(incidents: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "kind": "normal_evidence_correlation",
            "probe": "normal_correlation",
            "status": "anomaly" if incidents else "ok",
            "incidents": incidents,
        }

    @classmethod
    def _notify_incidents(
            cls,
            notify_results: List[Mapping[str, Any]],
            completion_by_probe: Mapping[str, Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        incidents = []
        for result in notify_results:
            context = cls._NOTIFY_CONTEXT.get(result.get("probe"))
            if context is None or result.get("status") != "anomaly":
                continue
            phase, stage, downstream_probes = context
            if any(completion_by_probe.get(probe, {}).get("status") != "ok"
                   for probe in downstream_probes):
                continue
            ranks = sorted({
                int(item["rank"])
                for item in result.get("late_ranks", [])
            })
            if not ranks:
                continue
            incidents.append({
                "classification": "pre_stage_arrival_skew",
                "phase": phase,
                "stage": stage,
                "ranks": ranks,
                "evidence": [result["probe"]],
            })
        return incidents

    @classmethod
    def correlate(
            cls,
            notify_results: List[Mapping[str, Any]],
            completion_results: List[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        by_probe = {result["probe"]: result for result in completion_results}
        notify_incidents = cls._notify_incidents(notify_results, by_probe)
        dispatch = by_probe.get("dispatch_final")
        combine = by_probe.get("combine_logical_recv")
        rdma = by_probe.get("dispatch_rdma_recv")

        if cls._is_global(dispatch) and cls._is_global(combine):
            evidence = ["dispatch_final", "combine_logical_recv"]
            if cls._is_global(rdma):
                evidence.append("dispatch_rdma_recv")
            return cls._result([{
                "classification": "global_data_path_slowdown",
                "scope": {"type": "ep_group"},
                "evidence": evidence,
            }] + notify_incidents)

        local_scope = cls._local_scope(dispatch, combine)
        if local_scope:
            evidence = ["dispatch_final", "combine_logical_recv"]
            if (rdma and rdma.get("status") == "anomaly" and
                    cls._implicated_ranks(rdma) &
                    cls._scope_ranks(local_scope)):
                evidence.append("dispatch_rdma_recv")
            return cls._result([{
                "classification": "localized_data_path_slowdown",
                "scope": local_scope,
                "evidence": evidence,
            }] + notify_incidents)

        completion_anomalies = [
            result["probe"]
            for result in completion_results
            if result.get("status") == "anomaly"
        ]
        if completion_anomalies:
            return cls._result([{
                "classification": "unclassified",
                "evidence": completion_anomalies,
            }] + notify_incidents)
        return cls._result(notify_incidents)


class NormalDiagnoser:
    """Deep interface for all normal-mode semantic diagnosis."""

    def __init__(
            self,
            config: Optional[NormalDiagnoseConfig] = None,
            node_ids: Optional[Sequence[int]] = None) -> None:
        self._config = config or NormalDiagnoseConfig()
        self._matrix = _MatrixDiagnoser(self._config, node_ids)

    def diagnose_notify(
            self,
            probe: str,
            duration_sum_ns: np.ndarray,
            count: np.ndarray) -> Dict[str, Any]:
        """Report ranks that entered a synchronizing Notify unusually late."""
        if probe not in _NOTIFY_PROBES:
            raise ValueError(f"unsupported normal Notify probe: {probe}")
        metrics = _ProbePreprocessor.notify(duration_sum_ns, count)
        valid_values = metrics.duration[metrics.valid]
        reference = 0.0
        ratios = np.zeros_like(metrics.duration)
        late_ranks: List[Dict[str, Any]] = []

        if valid_values.size:
            reference = float(np.median(valid_values))
            if reference > 0:
                ratios[metrics.valid] = valid_values / reference
                for rank in np.flatnonzero(metrics.valid):
                    if ratios[rank] <= self._config.notify_duration_ratio:
                        late_ranks.append({
                            "rank": int(rank),
                            "duration_ns": float(metrics.duration[rank]),
                            "duration_ratio": float(ratios[rank]),
                        })

        status = (
            "insufficient_data" if valid_values.size < 2 or reference <= 0
            else "anomaly" if late_ranks else "ok")
        return {
            "kind": "notify",
            "probe": probe,
            "status": status,
            "late_ranks": late_ranks,
            "metrics": {
                "reference_duration_ns": reference,
                "duration_ns": metrics.duration.tolist(),
                "duration_ratio": ratios.tolist(),
            },
        }

    def diagnose_completion(
            self,
            probe: str,
            cost_sum: np.ndarray,
            sample_count: np.ndarray,
            token_count: np.ndarray) -> Dict[str, Any]:
        """Diagnose a known completion probe using its intrinsic topology."""
        topology = _COMPLETION_TOPOLOGY.get(probe)
        if topology is None:
            raise ValueError(f"unsupported normal completion probe: {probe}")
        metrics = _ProbePreprocessor.completion(
            cost_sum, sample_count, token_count)
        return self._matrix.diagnose(
            probe, metrics, gateway=topology == "gateway")

    def correlate(
            self,
            notify_results: List[Mapping[str, Any]],
            completion_results: List[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """Classify Completion evidence and gated Notify anomalies."""
        return _IncidentClassifier.correlate(
            notify_results, completion_results)
