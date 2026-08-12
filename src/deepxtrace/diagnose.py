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


import threading
import time
import uuid
import os
from dataclasses import dataclass
import torch
# better to add following code after import torch
try:
    import torch_npu
    from torch_npu.contrib import transfer_to_npu
except ImportError:
    torch_npu = None
import logging
import torch.distributed as dist
import numpy as np
from typing import Optional, Tuple, List, Dict, Any
from logging.handlers import TimedRotatingFileHandler

from .normal_artifact import (
    NormalExportConfig,
    NormalWindowExporter,
)
from .normal_diagnose import NormalDiagnoseConfig, NormalDiagnoser


def _parse_bool_env(name: str, default: bool) -> bool:
    """Parse one boolean environment variable with an explicit default."""
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in ("1", "true", "on", "yes"):
        return True
    if normalized in ("0", "false", "off", "no"):
        return False
    raise ValueError(
        f"{name} must be one of 0/1, false/true, off/on, or no/yes")


@dataclass(frozen=True)
class DiagnoseRuntimeConfig:
    """Process-wide controls for creating and scheduling diagnosis."""

    enabled: bool = False
    enable_async: bool = True

    @classmethod
    def from_env(cls) -> "DiagnoseRuntimeConfig":
        return cls(
            enabled=_parse_bool_env("DEEPEP_DIAGNOSE_ENABLE", False),
            enable_async=_parse_bool_env("DEEPEP_DIAGNOSE_ASYNC", True),
        )


def _parse_log_detail_level(value: str) -> int:
    """Parse the shared LL/Normal log-detail level."""
    normalized = value.strip().lower()
    if normalized in ("false", "off", "no"):
        return 0
    if normalized in ("true", "on", "yes"):
        return 1
    try:
        level = int(normalized)
    except ValueError as error:
        raise ValueError(
            "DEEPEP_DIAGNOSE_LOG_DETAILS must be 0 or 1") from error
    if level not in (0, 1):
        raise ValueError(
            "DEEPEP_DIAGNOSE_LOG_DETAILS must be 0 or 1")
    return level


def _resolve_group_global_ranks(
        group: dist.ProcessGroup) -> Tuple[int, ...]:
    """Return global ranks ordered by their rank within ``group``."""
    get_global_rank = getattr(dist, "get_global_rank", None)
    if callable(get_global_rank):
        ranks = tuple(
            int(get_global_rank(group, group_rank))
            for group_rank in range(group.size()))
    else:
        get_process_group_ranks = getattr(
            dist, "get_process_group_ranks", None)
        if not callable(get_process_group_ranks):
            raise RuntimeError(
                "this PyTorch version cannot resolve EP process-group "
                "members to global ranks")
        ranks = tuple(
            int(rank) for rank in get_process_group_ranks(group))

    if len(ranks) != group.size() or len(set(ranks)) != len(ranks):
        raise RuntimeError(
            f"invalid EP process-group global rank mapping: {ranks}")
    return ranks


def _create_cpu_group(global_ranks: Tuple[int, ...]) -> dist.ProcessGroup:
    """Create the matching Gloo group without synchronizing non-members."""
    try:
        return dist.new_group(
            ranks=list(global_ranks),
            backend='gloo',
            use_local_synchronization=True)
    except TypeError as error:
        raise RuntimeError(
            "asynchronous subgroup diagnosis requires a PyTorch version "
            "whose dist.new_group supports use_local_synchronization") from error


def _resolve_normal_node_ids(
        global_ranks: Tuple[int, ...]) -> Optional[Tuple[int, ...]]:
    """Infer the node containing each EP rank from the launcher topology."""
    local_world_size = os.getenv("LOCAL_WORLD_SIZE")
    if not local_world_size:
        return None
    ranks_per_node = int(local_world_size)
    if ranks_per_node < 1:
        raise ValueError("LOCAL_WORLD_SIZE must be positive")
    return tuple(rank // ranks_per_node for rank in global_ranks)


class Diagnose:
    """
    Distributed large-scale EP is gradually becoming the main deployment strategy for MOE models. However, as the
        scale of EP increases, the risk of slowdowns in the Dispatch and Combine communication operators also rises.
    There are many factors, ranging from GPU hardware anomalies and imbalanced MOE computation to issues with communication
        links, all of which make the detection and localization of the DeepEP slow problems extremely challenging.
    To address this, we have designed a diagnosis module. Each rank collects the cumulative waiting time for receiving each token
        from other ranks and reports these statistics to rank 0. Based on the mean-normalized characteristics of the resulting
        analysis matrix, rank 0 can effectively detect and precisely localize slow anomalies in distributed communication.
    In addition, the impact of the overhead of this diagnostic module on performance can be ignored.

    Supports diagnosis of various slowdown scenarios, including:
        - 1. Slowdown caused by the destination rank.
        - 2. Slowdown caused by the source rank.
        - 3. Slowdown caused by the communication path between specific source and destination ranks.

    Maintains a statistical matrix of cumulative receive wait times: Matrix[src_rank, dst_rank], where each row represents a
        source rank and each column represents a destination rank.

    Example anomaly localization:
    1. Abnormal column 3: indicates destination rank 3 is slow.
    16   13   10  117   18   18   19   12
    10   19   11  118   16   16   16   13
    18   18   12  110   18   19   18   13
    13   18   16  112   12   11   18   18
    14   20   10  114   14   16   18   16
    20   20   15  114   19   13   15   18
    18   17   19  116   10   17   17   19
    15   17   20  118   13   13   15   14

    2. Abnormal row 6: indicates source rank 6 is slow.
    16   13   10   17   18   18   19   12
    10   19   11   18   16   16   16   13
    18   18   12   10   18   19   18   13
    13   18   16   12   12   11   18   18
    14   20   10   14   14   16   18   16
    20   20   15   14   19   13   15   18
    138  137  139  137  130  137  137  139
    15   17   20   18   13   13   15   14

    3. Abnormal entry (3, 4): indicates the path from src=3 to dst=4 is slow.
    16   13   10   17   18   18   19   12
    10   19   11   18   16   16   16   13
    18   18   12   10   18   19   18   15
    13   18   16   12   125  11   18   18
    14   20   10   14   14   16   18   16
    20   20   15   14   19   13   15   18
    18   17   19   17   10   17   17   19
    15   17   20   18   13   13   15   14

    Attributes:
        group: the communication group(i.e., the EP communication group).
        rank: the rank number relative to the EP communication group.
        group_global_ranks: global ranks ordered by their EP group rank.
        root_global_rank: global rank of EP group rank 0.
        group_size: the number of ranks in the group.
        interval: diagnose interval.
        enable_ll_diagnose: enable low latency mode diagnose.
        enable_normal_diagnose: enable normal mode diagnose.
        stop_diagnose: whether to stop diagnose.
        instance_id: diagnose instance id.
        logger: diagnose logger.
        ll_dispatch_wait_recv_cost_stats: a cumulative wait time for receiving each token.
                                                    shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
        ll_combine_wait_recv_cost_stats: a cumulative wait time for receiving each token.
                                                   shape `[num_ranks, num_ranks]` and be typed as `torch.int64`.
        normal_dispatch_final_completion_*_stats: local cost, token count, and sample count source vectors for final
                                                       receiver completion, shape `[num_ranks]` and typed as `torch.int64`.
        normal_dispatch_rdma_recv_completion_*_stats: local cost, token count, and sample count source-gateway
                                                       vectors for RDMA gateway completion, shape `[num_ranks]` and
                                                       typed as `torch.int64`.
        normal_combine_logical_recv_completion_*_stats: local cost, token count, and sample count source vectors for
                                                       logical source completion at the final receiver, shape
                                                       `[num_ranks]` and typed as `torch.int64`.
        cpu_group: the communication of `gloo` group.

    Environment variables:
        DEEPEP_DIAGNOSE_ENABLE: enable diagnosis through create_from_env. Default 0.
        DEEPEP_DIAGNOSE_ASYNC: select create_from_env's asynchronous collection schedule. Default 1.
        DEEPEP_DIAGNOSE_INTERVAL: controls the diagnose cycle period in seconds. Default 20.
        DEEPEP_DIAGNOSE_WARMING_TIME: controls the initial async warm-up period. Normal counters accumulated before
            this boundary are excluded. Default same as 'DEEPEP_DIAGNOSE_INTERVAL'.
        DEEPEP_DIAGNOSE_SYNC_STEP: controls the diagnose step counter. Default: 580.
        DEEPEP_DIAGNOSE_LOG_PATH: set the output file path for diagnose logs. Default ".".
        DEEPEP_DIAGNOSE_LOG_DETAILS: detail level: 0 for compact logs and 1 for all probe details plus full normal
            vectors/matrices. Default "0".
        DEEPEP_DIAGNOSE_THRESHOLD_COL: determine threshold for abnormal columns. Default 3.0.
        DEEPEP_DIAGNOSE_THRESHOLD_ROW: determine threshold for abnormal rows. Default 3.0.
        DEEPEP_DIAGNOSE_THRESHOLD_POINT: determine threshold for abnormal individual points. Default 5.0.
        DEEPEP_DIAGNOSE_EXCLUDING_ZEROS: controls whether excluding zeros in diagnose_matrix. Default 0.
        DEEPEP_DIAGNOSE_NORMAL_AXIS_SLOWDOWN_RATIO: minimum normal row/column slowdown ratio. Default 1.25.
        DEEPEP_DIAGNOSE_NORMAL_POINT_SLOWDOWN_RATIO: minimum normal point slowdown ratio. Default 2.0.
        DEEPEP_DIAGNOSE_NORMAL_HISTORY_MIN_WINDOWS: normal history windows required before global comparison. Default 3.
        DEEPEP_DIAGNOSE_NORMAL_HISTORY_WINDOWS: maximum normal history windows retained per probe. Default 16.
        DEEPEP_DIAGNOSE_NORMAL_GLOBAL_SLOWDOWN_RATIO: minimum normal global slowdown ratio. Default 1.3.
        DEEPEP_DIAGNOSE_NOTIFY_DURATION_RATIO: maximum duration/peer-median ratio for a late Notify rank. Default 0.25.
        DEEPEP_DIAGNOSE_NORMAL_EXPORT: export structured normal-window artifacts. Default 0.
        DEEPEP_DIAGNOSE_NORMAL_EXPORT_PATH: artifact output directory. Default log path or ".".
        DEEPEP_DIAGNOSE_NORMAL_EXPORT_EVERY: export every N normal windows. Default 1.
        DEEPEP_DIAGNOSE_NORMAL_EXPORT_KEEP: artifacts retained per diagnose instance. Default 10.

    """

    @classmethod
    def create_from_env(
            cls,
            group: dist.ProcessGroup,
            interval: int = 20,
            enable_ll_diagnose: bool = True,
            enable_normal_diagnose: bool = False,
            snapshot_stream: Optional[torch.cuda.Stream] = None
    ) -> Optional["Diagnose"]:
        """Create a consistently configured instance for an EP group.

        Every EP rank must call this factory. It returns ``None`` when
        diagnosis is disabled and rejects rank-local enable/schedule settings
        before any diagnostic collective or background thread is created.
        """
        config = DiagnoseRuntimeConfig.from_env()
        local_config = (config.enabled, config.enable_async)
        group_configs = [None] * group.size()
        dist.all_gather_object(group_configs, local_config, group)
        if any(item != local_config for item in group_configs):
            raise RuntimeError(
                "All EP ranks must use the same DEEPEP_DIAGNOSE_ENABLE and "
                f"DEEPEP_DIAGNOSE_ASYNC settings, but found {group_configs!r}")
        if not config.enabled:
            return None
        return cls(
            group=group,
            interval=interval,
            enable_ll_diagnose=enable_ll_diagnose,
            enable_normal_diagnose=enable_normal_diagnose,
            enable_async=config.enable_async,
            snapshot_stream=snapshot_stream)

    def __init__(
            self,
            group: dist.ProcessGroup,
            interval: int = 20,
            enable_ll_diagnose: bool = True,
            enable_normal_diagnose: bool = False,
            enable_async: bool = False,
            snapshot_stream: Optional[torch.cuda.Stream] = None) -> None:
        """
        Initialize the diagnose.

        Arguments:
            group: the communication group(i.e., the EP communication group).
            interval: diagnose interval. Default 20.
            enable_ll_diagnose: enable low latency mode diagnose. Default `True`.
            enable_normal_diagnose: enable normal mode diagnose. Default `False`.
            enable_async: enable async diagnose mode. Default `False`.
            snapshot_stream: CUDA stream that updates normal-mode counters. The
                async collector uses this stream to take an ordered snapshot.
                If `None`, async collection falls back to a best-effort direct
                D2H copy on a private stream.

        Notes:
            Use :meth:`create_from_env` when diagnosis enablement and
            collection mode should be controlled by the process environment.

        """

        # Check parameters
        assert group.size() != 0 and interval > 0, 'invalid parameter for diagnose'

        # Level 1 emits every probe detail together with full normal-mode
        # vectors and raw completion matrices.
        self.log_detail_level = _parse_log_detail_level(os.getenv(
            "DEEPEP_DIAGNOSE_LOG_DETAILS", "0"))
        self.enable_details = self.log_detail_level >= 1

        # Determine threshold for abnormal columns
        self.thres_col = float(os.getenv("DEEPEP_DIAGNOSE_THRESHOLD_COL", 3.0))
        # Determine threshold for abnormal rows
        self.thres_row = float(os.getenv("DEEPEP_DIAGNOSE_THRESHOLD_ROW", 3.0))
        # Determine threshold for abnormal individual points
        self.thres_point = float(
            os.getenv(
                "DEEPEP_DIAGNOSE_THRESHOLD_POINT",
                5.0))
        self.excluding_zeros = int(
            os.getenv("DEEPEP_DIAGNOSE_EXCLUDING_ZEROS", 0))

        # Initialize the diagnose
        self.group = group
        self.rank = group.rank()
        self.group_size = group.size()
        self.group_global_ranks = _resolve_group_global_ranks(group)
        self.root_global_rank = self.group_global_ranks[0]
        self.enable_ll_diagnose = enable_ll_diagnose
        self.enable_normal_diagnose = enable_normal_diagnose
        self.enable_async = enable_async
        self.snapshot_stream = snapshot_stream
        # Controls the diagnose cycle period in seconds. Default: 20
        self.interval = int(os.getenv("DEEPEP_DIAGNOSE_INTERVAL", interval))
        # Controls the diagnose warming up time. Default: same as interval
        self.warm_time = int(
            os.getenv(
                "DEEPEP_DIAGNOSE_WARMING_TIME",
                self.interval))
        # Controls the diagnose step counter. Default: 580
        self.sync_step = np.uint64(os.getenv("DEEPEP_DIAGNOSE_SYNC_STEP", 580))
        self.stop_diagnose = threading.Event()

        self.logger = Diagnose._setup_logger_internal(rank=self.rank)
        if (self.enable_async and self.enable_normal_diagnose and
                self.snapshot_stream is None):
            self.logger.warning(
                "[Diagnose] snapshot_stream=None: normal async diagnosis "
                "uses unordered best-effort D2H snapshots")
        # TODO: Use pinned memory optimization
        if self.enable_ll_diagnose:
            self.ll_dispatch_wait_recv_cost_stats = torch.zeros(
                (self.group_size, ), dtype=torch.int64, device='cuda')
            self.ll_combine_wait_recv_cost_stats = torch.zeros(
                (self.group_size, ), dtype=torch.int64, device='cuda')
            self.sync_ll_step_counter = np.uint64(0)
        if self.enable_normal_diagnose:
            self._normal_diagnoser = NormalDiagnoser(
                NormalDiagnoseConfig.from_env(),
                node_ids=_resolve_normal_node_ids(
                    self.group_global_ranks))
            self._normal_exporter = NormalWindowExporter(
                NormalExportConfig.from_env())
            self._normal_window_index = 0
            rank_vector_shape = (self.group_size, )
            normal_stats_layout = (
                ("normal_notify_full_kernel_duration_stats", (3, 2)),
                ("normal_dispatch_final_completion_cost_stats", rank_vector_shape),
                ("normal_dispatch_final_completion_sample_count_stats", rank_vector_shape),
                ("normal_dispatch_final_completion_token_count_stats", rank_vector_shape),
                ("normal_dispatch_rdma_recv_completion_cost_stats", rank_vector_shape),
                ("normal_dispatch_rdma_recv_completion_sample_count_stats", rank_vector_shape),
                ("normal_dispatch_rdma_recv_completion_token_count_stats", rank_vector_shape),
                ("normal_combine_logical_recv_completion_cost_stats", rank_vector_shape),
                ("normal_combine_logical_recv_completion_sample_count_stats", rank_vector_shape),
                ("normal_combine_logical_recv_completion_token_count_stats", rank_vector_shape),
            )
            total_numel = sum(
                int(np.prod(shape)) for _, shape in normal_stats_layout)
            self.normal_cumulative_stats = torch.zeros(
                total_numel, dtype=torch.int64, device='cuda')
            self._normal_stats_layout = {}
            offset = 0
            for name, shape in normal_stats_layout:
                numel = int(np.prod(shape))
                tensor = self.normal_cumulative_stats[offset:offset + numel].view(shape)
                setattr(self, name, tensor)
                self._normal_stats_layout[name] = (offset, offset + numel, shape)
                offset += numel
            # Both modes take one ordered D2D copy on the writer/DeepEP
            # communication stream. Sync gathers this stable GPU buffer on the
            # original NCCL EP group. Async moves it to pinned CPU memory on a
            # private stream before gathering through Gloo.
            self._normal_snapshot_gpu = torch.empty_like(
                self.normal_cumulative_stats)
            self._normal_snapshot_staged = torch.cuda.Event(
                blocking=False, enable_timing=False)
            if self.enable_async:
                self._normal_snapshot_cpu = torch.empty(
                    total_numel,
                    dtype=torch.int64,
                    device='cpu',
                    pin_memory=True)
                self._normal_d2h_stream = torch.cuda.Stream(
                    device=self.normal_cumulative_stats.device)
                self._normal_snapshot_ready = torch.cuda.Event(
                    blocking=False, enable_timing=False)
            self._normal_previous_totals = (
                np.zeros((self.group_size, total_numel), dtype=np.int64)
                if self.rank == 0 else None)

            # The six notify counters are a contiguous view inside the normal
            # cumulative block, so iteration and periodic snapshots share the
            # same monotonic source counters.
            self.normal_notify_dispatch_full_kernel_duration_ns_stats = \
                self.normal_notify_full_kernel_duration_stats[0, 0].view(1)
            self.normal_notify_dispatch_full_kernel_count_stats = \
                self.normal_notify_full_kernel_duration_stats[0, 1].view(1)
            self.normal_cached_notify_dispatch_full_kernel_duration_ns_stats = \
                self.normal_notify_full_kernel_duration_stats[1, 0].view(1)
            self.normal_cached_notify_dispatch_full_kernel_count_stats = \
                self.normal_notify_full_kernel_duration_stats[1, 1].view(1)
            self.normal_cached_notify_combine_full_kernel_duration_ns_stats = \
                self.normal_notify_full_kernel_duration_stats[2, 0].view(1)
            self.normal_cached_notify_combine_full_kernel_count_stats = \
                self.normal_notify_full_kernel_duration_stats[2, 1].view(1)
            self.sync_normal_step_counter = np.uint64(0)
        if self.enable_ll_diagnose or self.enable_normal_diagnose:
            if self.rank == 0:
                ubytes = torch.tensor(
                    list(
                        uuid.uuid4().bytes),
                    dtype=torch.uint8,
                    device='cuda')
            else:
                ubytes = torch.empty(16, dtype=torch.uint8, device='cuda')
            # Initialize the instance id
            dist.broadcast(
                ubytes, src=self.root_global_rank, group=group)
            self.instance_id = uuid.UUID(bytes=ubytes.cpu().numpy().tobytes())
            # Async collection gathers CPU-resident snapshots through Gloo so
            # the background thread does not issue collectives on DeepEP's
            # NCCL group. Sync collection remains on the original EP group.
            self.cpu_group = (
                _create_cpu_group(self.group_global_ranks)
                if self.enable_async else None)

    def get_stats_ll_stats_tensor(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the cumulative wait time for receiving each token under low-latency mode for statistical purposes,
        which is useful for detecting and precisely localizing slow anomalies.
        Each local tensor has shape `[num_ranks]` and dtype `torch.int64`.

        Returns:
            tuple[0]: ll_dispatch_wait_recv_cost_stats.
            tuple[1]: ll_combine_wait_recv_cost_stats.
        """
        return (
            self.ll_dispatch_wait_recv_cost_stats if self.enable_ll_diagnose else None,
            self.ll_combine_wait_recv_cost_stats if self.enable_ll_diagnose else None)

    def get_normal_dispatch_stats_tensor(
            self) -> Optional[Tuple[torch.Tensor, ...]]:
        """Return the opaque tensor bundle consumed by normal dispatch.

        The bundle contains both cached and non-cached Notify counters,
        followed by final and RDMA receive completion counters. Callers should
        pass it directly as DeepEP's ``normal_dispatch_stats`` argument.
        """
        if not self.enable_normal_diagnose:
            return None
        return (
            self.normal_notify_dispatch_full_kernel_duration_ns_stats,
            self.normal_notify_dispatch_full_kernel_count_stats,
            self.normal_cached_notify_dispatch_full_kernel_duration_ns_stats,
            self.normal_cached_notify_dispatch_full_kernel_count_stats,
            self.normal_dispatch_final_completion_cost_stats,
            self.normal_dispatch_final_completion_sample_count_stats,
            self.normal_dispatch_final_completion_token_count_stats,
            self.normal_dispatch_rdma_recv_completion_cost_stats,
            self.normal_dispatch_rdma_recv_completion_sample_count_stats,
            self.normal_dispatch_rdma_recv_completion_token_count_stats,
        )

    def get_normal_combine_stats_tensor(
            self) -> Optional[Tuple[torch.Tensor, ...]]:
        """Return the opaque tensor bundle consumed by normal combine.

        The bundle contains cached Notify counters followed by logical receive
        completion counters. Callers should pass it directly as DeepEP's
        ``normal_combine_stats`` argument.
        """
        if not self.enable_normal_diagnose:
            return None
        return (
            self.normal_cached_notify_combine_full_kernel_duration_ns_stats,
            self.normal_cached_notify_combine_full_kernel_count_stats,
            self.normal_combine_logical_recv_completion_cost_stats,
            self.normal_combine_logical_recv_completion_sample_count_stats,
            self.normal_combine_logical_recv_completion_token_count_stats,
        )

    def get_instance_id(self):
        """
        Get the instance id.

        Returns:
            instance_id: diagnose instance id.
        """
        return self.instance_id

    @staticmethod
    def _unsigned_counter_delta(
            current_totals: np.ndarray,
            previous_totals: np.ndarray) -> np.ndarray:
        """Return a rollover-safe delta for raw int64 counter bit patterns.

        CUDA updates these counters through ``unsigned long long`` atomics while
        PyTorch transports the same 64 bits as signed int64. Treating both
        snapshots as uint64 makes a single 2**64 rollover transparent. A window
        delta above INT64_MAX is rejected because it most likely means an epoch
        reset or a mismatched snapshot, and cannot be represented by the
        downstream diagnostic matrices.
        """
        if current_totals.shape != previous_totals.shape:
            raise ValueError(
                "cumulative counter snapshot shapes differ: "
                f"{current_totals.shape} != {previous_totals.shape}")
        current_bits = np.ascontiguousarray(
            current_totals, dtype=np.int64).view(np.uint64)
        previous_bits = np.ascontiguousarray(
            previous_totals, dtype=np.int64).view(np.uint64)
        delta_bits = np.subtract(
            current_bits, previous_bits, dtype=np.uint64)
        if np.any(delta_bits > np.uint64(np.iinfo(np.int64).max)):
            raise OverflowError(
                "cumulative counter delta exceeds INT64_MAX; "
                "the producer epoch may have restarted or the snapshot "
                "interval is too large")
        return delta_bits.astype(np.int64)

    def _snapshot_normal_cumulative_stats_internal(
            self) -> Optional[torch.Tensor]:
        """Take one snapshot of every normal cumulative counter.

        Sync collection returns a stable GPU snapshot after waiting for the
        writer-stream D2D boundary; the caller gathers it on the original NCCL
        EP group. Async collection moves the stable snapshot to pinned CPU
        storage on a private stream for Gloo gather. Without a writer stream,
        async collection uses an explicitly best-effort direct D2H copy.
        """
        stream = self.snapshot_stream
        if stream is None:
            if self.enable_async:
                d2h_stream = self._normal_d2h_stream
                with torch.cuda.stream(d2h_stream):
                    self._normal_snapshot_cpu.copy_(
                        self.normal_cumulative_stats, non_blocking=True)
                    self._normal_snapshot_ready.record(d2h_stream)
                self._normal_snapshot_ready.synchronize()
                return self._normal_snapshot_cpu

            # The caller owns the sync boundary, but without the writer stream
            # only a device-wide wait can order earlier counter updates.
            torch.cuda.synchronize(self.normal_cumulative_stats.device)
            stream = torch.cuda.current_stream(
                self.normal_cumulative_stats.device)

        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                return None
            self._normal_snapshot_gpu.copy_(
                self.normal_cumulative_stats, non_blocking=True)
            self._normal_snapshot_staged.record(stream)

        if not self.enable_async:
            # Sync mode may block the caller. Waiting on the staged event makes
            # the D2D snapshot complete before NCCL reads the stable buffer.
            self._normal_snapshot_staged.synchronize()
            return self._normal_snapshot_gpu

        d2h_stream = self._normal_d2h_stream
        with torch.cuda.stream(d2h_stream):
            d2h_stream.wait_event(self._normal_snapshot_staged)
            self._normal_snapshot_cpu.copy_(
                self._normal_snapshot_gpu, non_blocking=True)
            self._normal_snapshot_ready.record(d2h_stream)
        self._normal_snapshot_ready.synchronize()
        return self._normal_snapshot_cpu

    def _gather_normal_cumulative_totals_internal(
            self) -> Optional[np.ndarray]:
        local_snapshot = self._snapshot_normal_cumulative_stats_internal()
        if local_snapshot is None:
            return None

        gathered = ([torch.empty_like(local_snapshot)
                     for _ in range(self.group_size)]
                    if self.rank == 0 else None)
        dist.gather(
            local_snapshot,
            gather_list=gathered,
            group=self.cpu_group if self.enable_async else self.group,
            dst=self.root_global_rank)
        if self.rank != 0:
            return None
        if gathered[0].is_cuda:
            return torch.stack(
                [tensor.cpu() for tensor in gathered], dim=0).numpy()
        return np.stack([tensor.numpy() for tensor in gathered], axis=0)

    def _normal_delta_view(
            self, delta_totals: np.ndarray, name: str) -> np.ndarray:
        start, end, shape = self._normal_stats_layout[name]
        return delta_totals[:, start:end].reshape(
            (delta_totals.shape[0],) + tuple(shape))

    @staticmethod
    def _normal_log_detail_view(
            result: Dict[str, Any]) -> Dict[str, Any]:
        """Build a compact probe-keyed view for normal detail logs."""
        if result.get("kind") != "notify":
            return {
                key: value
                for key, value in result.items()
                if key != "kind"
            }
        metrics = result.get("metrics", {})
        return {
            "probe": result.get("probe"),
            "status": result.get("status"),
            "reference_duration_ns": metrics.get(
                "reference_duration_ns", 0.0),
            "late_ranks": result.get("late_ranks", []),
        }

    @staticmethod
    def _round_normal_log_floats(value: Any) -> Any:
        """Round displayed floats without changing diagnosis results."""
        if isinstance(value, (float, np.floating)):
            return round(float(value), 2)
        if isinstance(value, dict):
            return {
                key: Diagnose._round_normal_log_floats(item)
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [
                Diagnose._round_normal_log_floats(item)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                Diagnose._round_normal_log_floats(item)
                for item in value
            )
        return value

    def _normal_log_detail_level_internal(self) -> int:
        """Return the configured level while supporting older test fixtures."""
        if hasattr(self, "log_detail_level"):
            return int(self.log_detail_level)
        return 1 if getattr(self, "enable_details", False) else 0

    def _log_normal_results_internal(
            self,
            results: List[Dict[str, Any]],
            window_index: int,
            values_by_probe: Optional[
                Dict[str, Dict[str, Any]]] = None) -> None:
        """Log one compact window summary and the requested probe details."""
        probe_results = [
            result for result in results
            if result.get("probe") != "normal_correlation"
        ]
        correlation = next(
            (result for result in results
             if result.get("probe") == "normal_correlation"),
            {})
        summary = self._round_normal_log_floats({
            "diagnosis_status": correlation.get("status", "unknown"),
            "probe_statuses": {
                result.get("probe", "unknown"):
                    result.get("status", "unknown")
                for result in probe_results
            },
            "incidents": correlation.get("incidents", []),
        })
        log_prefix = (
            f"[Diagnose] InstanceID: {self.instance_id} "
            f"EPSize: {self.group_size} "
            f"WindowIndex: {int(window_index)}")
        self.logger.info(f"{log_prefix}, normal summary: {summary}")

        detail_level = self._normal_log_detail_level_internal()
        detail_results = (
            probe_results if detail_level >= 1 else
            [result for result in probe_results
             if result.get("status") != "ok"])
        for result in detail_results:
            detail = self._round_normal_log_floats(
                self._normal_log_detail_view(result))
            self.logger.info(f"{log_prefix}, normal detail: {detail}")
            if detail_level < 1 or values_by_probe is None:
                continue
            values = values_by_probe.get(result.get("probe"))
            if values is None:
                continue
            payload = self._round_normal_log_floats({
                "probe": result.get("probe"),
                **values,
            })
            self.logger.info(
                f"{log_prefix}, normal values: {payload}")

    def _diagnose_normal_delta_internal(
            self, delta_totals: np.ndarray) -> List[Dict[str, Any]]:
        """Diagnose one complete cumulative-counter delta on rank 0.

        Results are ordered as the three Notify probes, two Dispatch
        completion probes, the Combine completion probe, and cross-probe
        evidence correlation.  The positional stats schema itself is unchanged.
        """
        def matrix(name: str) -> np.ndarray:
            # Gathered vectors are indexed [dst_rank, src_rank].
            return self._normal_delta_view(delta_totals, name).T

        exporter = getattr(self, "_normal_exporter", None)
        window_index = getattr(self, "_normal_window_index", 0)
        values_by_probe: Optional[Dict[str, Dict[str, Any]]] = (
            {} if self._normal_log_detail_level_internal() >= 1 else None)
        export_arrays: Optional[Dict[str, np.ndarray]] = (
            {} if exporter is not None and
            exporter.should_export(window_index) else None)
        notify = self._normal_delta_view(
            delta_totals, "normal_notify_full_kernel_duration_stats")
        notify_results = []
        for index, name in enumerate((
                "notify_dispatch",
                "cached_notify_dispatch",
                "cached_notify_combine")):
            duration_sum = notify[:, index, 0]
            count = notify[:, index, 1]
            result = self._normal_diagnoser.diagnose_notify(
                name, duration_sum, count)
            notify_results.append(result)
            if values_by_probe is not None:
                values_by_probe[name] = {
                    "shape": [int(duration_sum.size)],
                    "duration_ns": result["metrics"]["duration_ns"],
                }
            if export_arrays is not None:
                export_arrays[f"{name}_duration_sum_ns"] = duration_sum
                export_arrays[f"{name}_count"] = count
                export_arrays[f"{name}_duration_ns"] = np.asarray(
                    result["metrics"]["duration_ns"], dtype=np.float64)

        completion_inputs = (
            (
                "dispatch_final",
                matrix("normal_dispatch_final_completion_cost_stats"),
                matrix(
                    "normal_dispatch_final_completion_sample_count_stats"),
                matrix(
                    "normal_dispatch_final_completion_token_count_stats"),
            ),
            (
                "dispatch_rdma_recv",
                matrix(
                    "normal_dispatch_rdma_recv_completion_cost_stats"),
                matrix(
                    "normal_dispatch_rdma_recv_completion_sample_count_stats"),
                matrix(
                    "normal_dispatch_rdma_recv_completion_token_count_stats"),
            ),
            (
                "combine_logical_recv",
                matrix(
                    "normal_combine_logical_recv_completion_cost_stats"),
                matrix(
                    "normal_combine_logical_recv_completion_sample_count_stats"),
                matrix(
                    "normal_combine_logical_recv_completion_token_count_stats"),
            ),
        )
        completion_results = []
        for probe, cost, sample_count, token_count in completion_inputs:
            completion_results.append(
                self._normal_diagnoser.diagnose_completion(
                    probe, cost, sample_count, token_count))
            if values_by_probe is not None:
                values_by_probe[probe] = {
                    "shape": list(cost.shape),
                    "cost_sum_cycles": cost.tolist(),
                    "sample_count": sample_count.tolist(),
                    "token_count": token_count.tolist(),
                }
            if export_arrays is not None:
                export_arrays[f"{probe}_cost_sum_cycles"] = cost
                export_arrays[f"{probe}_sample_count"] = sample_count
                export_arrays[f"{probe}_token_count"] = token_count
                export_arrays[
                    f"{probe}_cost_per_sample_cycles"] = np.divide(
                        cost,
                        sample_count,
                        out=np.zeros_like(cost, dtype=np.float64),
                        where=sample_count > 0)

        correlation = self._normal_diagnoser.correlate(
            notify_results, completion_results)
        results = notify_results + completion_results + [correlation]
        self._log_normal_results_internal(
            results, window_index, values_by_probe)

        if export_arrays is not None:
            try:
                artifact_path = exporter.export(
                    instance_id=str(self.instance_id),
                    ep_size=self.group_size,
                    window_index=window_index,
                    arrays=export_arrays)
                if artifact_path is not None:
                    self.logger.info(
                        f"[Diagnose] InstanceID: {self.instance_id} "
                        f"EPSize: {self.group_size}, normal artifact: "
                        f"{artifact_path}")
            except Exception as error:
                self.logger.warning(
                    f"[Diagnose] InstanceID: {self.instance_id} "
                    f"EPSize: {self.group_size}, normal artifact export "
                    f"failed: {error}")
        return results

    def _collect_normal_window_internal(self) -> List[Dict[str, Any]]:
        current_totals = self._gather_normal_cumulative_totals_internal()
        if self.rank != 0 or current_totals is None:
            return []
        delta_totals = self._unsigned_counter_delta(
            current_totals, self._normal_previous_totals)
        self._normal_window_index = getattr(
            self, "_normal_window_index", 0) + 1
        results = self._diagnose_normal_delta_internal(delta_totals)
        self._normal_previous_totals = current_totals.copy()
        return results

    def _prime_normal_window_internal(self) -> None:
        """Discard counters accumulated before the async warm-up boundary.

        Normal counters are monotonic, so warm-up data is excluded by saving a
        complete cumulative snapshot as the next window's starting point. No
        diagnosis, baseline update, window indexing, or artifact export occurs.
        """
        current_totals = self._gather_normal_cumulative_totals_internal()
        if self.rank == 0:
            if current_totals is None:
                raise RuntimeError(
                    "normal warm-up boundary snapshot was not available")
            self._normal_previous_totals = current_totals.copy()

    @staticmethod
    def _setup_logger_internal(
            log_prefix="diagnose",
            when="midnight",
            interval=1,
            backupCount=2,
            rank=None):
        logger = logging.getLogger(
            f'diagnose_logger{"" if rank is None else f"_rank{rank}"}')
        # stops searching up the hierarchy whenever a logger with the
        # ‘propagate’ attribute set to false is found.
        logger.propagate = False
        logger.setLevel(logging.INFO)
        log_name = f"{log_prefix}{'' if rank is None else f'_rank{rank}'}.log"
        # Set the output file path for diagnose logs. Default ".".
        log_dir = os.environ.get('DEEPEP_DIAGNOSE_LOG_PATH', '.')
        os.makedirs(log_dir, exist_ok=True)
        file = os.path.join(log_dir, log_name)
        handler = TimedRotatingFileHandler(
            file,
            when=when,
            interval=interval,
            backupCount=backupCount,
            encoding='utf-8')
        formatter = logging.Formatter(
            '[%(asctime)s.%(msecs)03d] %(message)s',
            datefmt='%Y-%m-%dT%H:%M:%S')
        handler.setFormatter(formatter)
        if not logger.hasHandlers():
            logger.addHandler(handler)
        return logger

    @staticmethod
    def diagnose_matrix(
        mat, thres_col=3.0, thres_row=3.0, thres_point=5.0,
        suppress_points_in_strong_rowscols=True, excluding_zeros=0
    ):
        """
        Detect abnormal columns, rows, and individual points in a 2D wait-time matrix.

        Arguments:
            mat (np.ndarray): 2D array where mat[i, j] is the waiting time of source i for destination j.
            thres_col (float): Threshold for abnormal columns.
            thres_row (float): Threshold for abnormal rows.
            thres_point (float): Threshold for abnormal individual points.
            suppress_points_in_strong_rowscols (bool): If True, exclude points already in detected abnormal rows/columns.

        Returns:
            dict: {
                "abnormal_cols": List[List[int, float, float]],  # abnormal column indices, [col_index, mean_value, normalized_value]
                "abnormal_rows": List[List[int, float, float]],  # abnormal row indices, [rol_index, mean_value, normalized_value]
                "abnormal_points": List[List[int, int, float, float]]  # abnormal points, [row, col, value, normalized_value]
            }
        """
        # 1. Check for abnormal columns
        col_means = mat.mean(axis=0)
        # z_col = (col_means - col_means.mean()) / (col_means.std() + 1e-8)
        z_col = col_means / (col_means.mean() + 1e-8)
        abnormal_cols = [
            [j, col_means[j], z_col[j]]
            for j in np.where(z_col > thres_col)[0]
        ]

        # 2. Check for abnormal rows
        row_means = mat.mean(axis=1)
        # z_row = (row_means - row_means.mean()) / (row_means.std() + 1e-8)
        z_row = row_means / (row_means.mean() + 1e-8)
        abnormal_rows = [
            [i, row_means[i], z_row[i]]
            for i in np.where(z_row > thres_row)[0]
        ]

        # 3. Check for abnormal single points
        if excluding_zeros == 0:
            # z_all = (mat - mat.mean()) / (mat.std() + 1e-8)
            z_all = mat / (mat.mean() + 1e-8)
        elif excluding_zeros == 1:
            nonzero_values = mat[mat != 0]
            if len(nonzero_values) > 0:
                mean_val = nonzero_values.mean()
                z_all = mat / (mean_val + 1e-8)
            else:
                z_all = mat

        # Get all positions with z-score > threshold
        abnormal_points = [
            [i, j, mat[i, j], z_all[i, j]]
            for i in range(mat.shape[0])
            for j in range(mat.shape[1])
            if z_all[i, j] > thres_point
        ]
        # Optionally remove points that are in already detected abnormal rows
        # or columns
        if suppress_points_in_strong_rowscols:
            strong_rows = [row[0] for row in abnormal_rows]
            strong_cols = [col[0] for col in abnormal_cols]
            abnormal_points = [
                [i, j, v, z] for [i, j, v, z] in abnormal_points
                if i not in strong_rows and j not in strong_cols
            ]

        # 4. Return for automatic processing
        return {
            "abnormal_cols": abnormal_cols,
            "abnormal_rows": abnormal_rows,
            "abnormal_points": abnormal_points
        }

    def _reset_ll_stats(self):
        # Make LL dispatch/combine stats tensor zero
        self.ll_dispatch_wait_recv_cost_stats.zero_()
        self.ll_combine_wait_recv_cost_stats.zero_()

    def _diagnose_internal(self):
        def run_diagnose(prime_normal=False):
            try:
                if self.enable_ll_diagnose:
                    self._gather_diagnose_stats_internal(
                        [self.ll_dispatch_wait_recv_cost_stats,
                         self.ll_combine_wait_recv_cost_stats])
                    self._reset_ll_stats()

                if self.enable_normal_diagnose:
                    if prime_normal:
                        self._prime_normal_window_internal()
                    else:
                        self._collect_normal_window_internal()

            except Exception as e:
                self.logger.info(
                    f"[Diagnose] InstanceID: {self.instance_id} EPSize: {self.group_size} Rank: {self.rank} dist error: {e}, diagnose thread exit.")
                logging.shutdown()
                return False
            return True

        # Wait for the main program to warm up, such as inference engine JIT or
        # graph pattern compilation time.
        if self.stop_diagnose.wait(self.warm_time):
            return
        if self.enable_normal_diagnose:
            # Establish the cumulative-counter boundary after warm-up without
            # diagnosing or teaching the baseline from warm-up activity.
            if not run_diagnose(prime_normal=True):
                return
            if self.stop_diagnose.wait(self.interval):
                return
        while not self.stop_diagnose.is_set():
            if not run_diagnose():
                return
            if self.stop_diagnose.wait(self.interval):
                return

    def _gather_diagnose_stats_internal(
            self, stats_list, count_stats_list=None, names=None, matrix_labels=None, value_labels=None) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if torch.cuda.is_current_stream_capturing():
            return results
        if not self.enable_async:
            group = self.group
            stats_tensor = torch.stack(stats_list, dim=0)   # (N, num_ranks)
            count_tensor = torch.stack(
                count_stats_list, dim=0) if count_stats_list is not None else None
        else:
            group = self.cpu_group
            stats_tensor = torch.stack(
                stats_list, dim=0).cpu()   # (N, num_ranks)
            count_tensor = torch.stack(
                count_stats_list, dim=0).cpu() if count_stats_list is not None else None
        gather_tensor = [
            torch.zeros_like(stats_tensor) for _ in range(
                self.group_size)] if self.rank == 0 else None
        dist.gather(
            stats_tensor,
            gather_list=gather_tensor,
            group=group,
            dst=self.root_global_rank)
        count_gather_tensor = None
        if count_tensor is not None:
            count_gather_tensor = [
                torch.zeros_like(count_tensor) for _ in range(
                    self.group_size)] if self.rank == 0 else None
            dist.gather(
                count_tensor,
                gather_list=count_gather_tensor,
                group=group,
                dst=self.root_global_rank)
        # The numpy is not permitted when stream is capturing
        if self.rank == 0 and (not torch.cuda.is_current_stream_capturing()):
            if gather_tensor[0].is_cuda:
                stats_arr = torch.stack(
                    [it.cpu() for it in gather_tensor], dim=0).numpy()
            else:
                stats_arr = torch.stack(gather_tensor, dim=0).numpy()
            count_arr = None
            if count_gather_tensor is not None:
                if count_gather_tensor[0].is_cuda:
                    count_arr = torch.stack(
                        [it.cpu() for it in count_gather_tensor], dim=0).numpy()
                else:
                    count_arr = torch.stack(count_gather_tensor, dim=0).numpy()
            results = self._diagnose_gathered_stats_internal(
                stats_arr,
                count_arr=count_arr,
                names=names,
                matrix_labels=matrix_labels,
                value_labels=value_labels)
        return results

    def _diagnose_gathered_stats_internal(
            self,
            stats_arr: np.ndarray,
            count_arr: Optional[np.ndarray] = None,
            names=None,
            matrix_labels=None,
            value_labels=None) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        if names is None:
            names = ["DispatchFinalCompletion", "Combine"]
            if stats_arr.shape[1] <= 2:
                names = ["Dispatch", "Combine"]
        for i, name in enumerate(names[:stats_arr.shape[1]]):
            if stats_arr.ndim == 3:
                cost_matrix = stats_arr[:, i, :].T
                count_matrix = count_arr[:, i, :].T if count_arr is not None else None
            elif stats_arr.ndim == 4:
                cost_matrix = stats_arr[:, i, :, :].sum(axis=0)
                count_matrix = count_arr[:, i, :, :].sum(axis=0) if count_arr is not None else None
            else:
                raise RuntimeError(
                    f"Unsupported diagnose stats shape: {stats_arr.shape}")
            if count_matrix is not None:
                matrix = np.divide(
                    cost_matrix,
                    count_matrix,
                    out=np.zeros_like(cost_matrix, dtype=np.float64),
                    where=count_matrix != 0)
            else:
                matrix = cost_matrix
            res = Diagnose.diagnose_matrix(
                matrix,
                thres_col=self.thres_col,
                thres_row=self.thres_row,
                thres_point=self.thres_point,
                excluding_zeros=self.excluding_zeros)
            results.append(res)
            matrix_label = "src_rank, dst_rank"
            if matrix_labels is not None and i < len(matrix_labels):
                matrix_label = matrix_labels[i]
            value_label = "Wait Recv Cost Per Token"
            if value_labels is not None and i < len(value_labels):
                value_label = value_labels[i]
            self.logger.info(
                f"[Diagnose] InstanceID: {self.instance_id} EPSize: {self.group_size}, "
                f"diagnose: {res}, {name} {value_label} Matrix[{matrix_label}]")
            if self.enable_details:
                for idx, row in enumerate(matrix):
                    self.logger.info(
                        f"rank={idx} [{' '.join(f'{val:8.2f}' for val in row)}]")
        return results

    def diagnose_ll_sync(self, diagnose_step: int = 0) -> List[Dict[str, Any]]:
        """
        Perform synchronous diagnosis for low latency (LL) DeepEP mode every `step_round` steps.

        This method runs synchronously and returns diagnosis results for
        both dispatch and combine phases.
        All diagnosis results are gathered to rank 0.

        Notes:
        In synchronous (sync) mode, **all ranks in the EP domain must call this
        function at the same code location (for example, once every 580 steps)**.
        Failing to do so can result in deadlocks or hangs due to distributed synchronization.

        Returns:
            List[Dict[str, Any]]: A list containing low-latency Dispatch and
                Combine row, column, and point diagnosis results.
        """
        assert self.enable_async is False, "diagnose_ll_sync() can only be called when 'self.enable_async' is False."
        if not self.enable_ll_diagnose:
            return None

        # The value priority set by diagnose_step is higher than self.sync_step
        step_round = diagnose_step if diagnose_step != 0 else self.sync_step
        self.sync_ll_step_counter += 1
        if self.sync_ll_step_counter % step_round != 0:
            return None
        res = self._gather_diagnose_stats_internal(
            [self.ll_dispatch_wait_recv_cost_stats, self.ll_combine_wait_recv_cost_stats])

        # Make LL dispatch/combine stats tensor zero
        self._reset_ll_stats()
        return res

    def diagnose_normal_sync(
            self, diagnose_step: int = 0) -> List[Dict[str, Any]]:
        """
        Perform synchronous diagnosis for normal DeepEP mode every `step_round` steps.

        This method runs synchronously and returns semantic Notify, Dispatch,
        Combine, and cross-probe correlation results.
        All diagnosis results are gathered to rank 0.

        Notes:
        In synchronous (sync) mode, **all ranks in the EP domain must call this
        function at the same code location (for example, once every 580 steps)**.
        Failing to do so can result in deadlocks or hangs due to distributed synchronization.

        Returns:
            List[Dict[str, Any]]: On rank 0, seven structured results ordered
                as Notify, Dispatch, Combine, and evidence correlation. Other
                ranks return an empty list after contributing their counters.
        """
        if self.enable_async:
            raise RuntimeError(
                "diagnose_normal_sync() requires "
                "DEEPEP_DIAGNOSE_ASYNC=0")
        if not self.enable_normal_diagnose:
            return None

        # The value priority set by diagnose_step is higher than self.sync_step
        step_round = diagnose_step if diagnose_step != 0 else self.sync_step
        self.sync_normal_step_counter += 1
        if self.sync_normal_step_counter % step_round != 0:
            return None

        return self._collect_normal_window_internal()

    def start(self):
        """Start collection when the configured schedule is asynchronous."""
        if not self.enable_async:
            return None
        return self.start_async_diagnose()

    def stop(self):
        """Stop collection without exposing schedule details to the caller."""
        if not self.enable_async:
            return None
        return self.stop_async_diagnose()

    def start_async_diagnose(self):
        """
        Start the asynchronous diagnosis thread for both low latency and normal DeepEP modes.
        This method launches a background thread which will periodically perform diagnosis.
        All diagnosis results are gathered to rank 0.

        Returns:
            thread: The started diagnosis thread object.

        """
        assert self.enable_async is True, "start_async_diagnose() can only be called when 'self.enable_async' is True."

        if not self.enable_ll_diagnose and not self.enable_normal_diagnose:
            return None

        self._diagnose_thread = threading.Thread(
            target=self._diagnose_internal,
            name="deepxtrace-periodic-diagnose",
            daemon=True)
        self._diagnose_thread.start()
        return self._diagnose_thread

    def stop_async_diagnose(self):
        """
        Stop the asynchronous diagnosis.

        This method signals the background diagnosis thread (if running) to stop.
        """
        assert self.enable_async is True, "stop_async_diagnose() can only be called when 'self.enable_async' is True."

        if not self.enable_ll_diagnose and not self.enable_normal_diagnose:
            return None

        self.stop_diagnose.set()
        diagnose_thread = getattr(self, "_diagnose_thread", None)
        if diagnose_thread is not None and diagnose_thread is not threading.current_thread():
            diagnose_thread.join(timeout=5.0)
            self._diagnose_thread = None
