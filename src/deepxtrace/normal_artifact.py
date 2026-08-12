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

"""Structured artifacts for one normal-mode diagnosis window."""

import glob
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


NORMAL_WINDOW_ARTIFACT_SCHEMA_VERSION = 2

NOTIFY_PROBES = (
    "notify_dispatch",
    "cached_notify_dispatch",
    "cached_notify_combine",
)

COMPLETION_PROBES = (
    "dispatch_final",
    "dispatch_rdma_recv",
    "combine_logical_recv",
)

NOTIFY_METRICS = {
    "duration": ("duration_ns", "ns"),
    "lateness": ("lateness_ns", "ns"),
    "count": ("count", "calls"),
    "duration_sum": ("duration_sum_ns", "ns"),
}

COMPLETION_METRICS = {
    "cost_per_sample": ("cost_per_sample_cycles", "cycles/sample"),
    "cost_sum": ("cost_sum_cycles", "cycles"),
    "sample_count": ("sample_count", "samples"),
    "token_count": ("token_count", "tokens"),
}


def _env_enabled(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() not in ("0", "false", "off")


@dataclass(frozen=True)
class NormalExportConfig:
    """Configuration for optional rank-0 normal-window artifact export."""

    enabled: bool = False
    path: str = "."
    every_n_windows: int = 1
    keep_last: int = 10

    def __post_init__(self) -> None:
        if not self.path:
            raise ValueError("path cannot be empty")
        if self.every_n_windows < 1:
            raise ValueError("every_n_windows must be positive")
        if self.keep_last < 1:
            raise ValueError("keep_last must be positive")

    @classmethod
    def from_env(cls) -> "NormalExportConfig":
        """Build export configuration from DeepXTrace environment variables."""
        return cls(
            enabled=_env_enabled("DEEPEP_DIAGNOSE_NORMAL_EXPORT"),
            path=os.getenv(
                "DEEPEP_DIAGNOSE_NORMAL_EXPORT_PATH",
                os.getenv("DEEPEP_DIAGNOSE_LOG_PATH", ".")),
            every_n_windows=int(os.getenv(
                "DEEPEP_DIAGNOSE_NORMAL_EXPORT_EVERY", "1")),
            keep_last=int(os.getenv(
                "DEEPEP_DIAGNOSE_NORMAL_EXPORT_KEEP", "10")),
        )


@dataclass(frozen=True)
class NormalWindowMetric:
    """One validated metric loaded from a normal-window artifact."""

    probe: str
    metric: str
    values: np.ndarray
    unit: str
    axes: Tuple[str, ...]
    metadata: Mapping[str, Any]


class NormalWindowExporter:
    """Write and retain compressed, structured normal-window artifacts."""

    def __init__(self, config: Optional[NormalExportConfig] = None) -> None:
        self.config = config or NormalExportConfig()

    def should_export(self, window_index: int) -> bool:
        return (
            self.config.enabled and
            window_index % self.config.every_n_windows == 0
        )

    def export(
            self,
            *,
            instance_id: str,
            ep_size: int,
            window_index: int,
            arrays: Mapping[str, np.ndarray],
            metadata: Optional[Mapping[str, Any]] = None) -> Optional[str]:
        """Atomically write one artifact and return its path when enabled."""
        if not self.should_export(window_index):
            return None
        if ep_size < 1:
            raise ValueError("ep_size must be positive")
        if window_index < 1:
            raise ValueError("window_index must be positive")

        os.makedirs(self.config.path, exist_ok=True)
        safe_instance_id = re.sub(
            r"[^A-Za-z0-9_.-]", "_", str(instance_id))
        filename = (
            f"normal_window_{safe_instance_id}_{window_index:06d}.npz")
        output_path = os.path.join(self.config.path, filename)
        temporary_path = f"{output_path}.tmp.npz"

        document: Dict[str, Any] = dict(metadata or {})
        document.update({
            "artifact_schema_version":
                NORMAL_WINDOW_ARTIFACT_SCHEMA_VERSION,
            "instance_id": str(instance_id),
            "ep_size": int(ep_size),
            "window_index": int(window_index),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        })

        payload: Dict[str, np.ndarray] = {}
        for name, value in arrays.items():
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError(
                    f"normal artifact array {name!r} cannot contain objects")
            if not np.issubdtype(array.dtype, np.number):
                raise TypeError(
                    f"normal artifact array {name!r} must be numeric")
            payload[name] = array
        payload["metadata_json"] = np.asarray(
            json.dumps(document, sort_keys=True))

        try:
            np.savez_compressed(temporary_path, **payload)
            os.replace(temporary_path, output_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

        self._prune(safe_instance_id)
        return output_path

    def _prune(self, safe_instance_id: str) -> None:
        pattern = os.path.join(
            self.config.path,
            f"normal_window_{safe_instance_id}_*.npz")
        # Window indices are zero-padded in filenames, so lexical order is
        # deterministic even when the filesystem records identical mtimes for
        # several fast consecutive exports.
        artifacts = sorted(glob.glob(pattern))
        for artifact in artifacts[:-self.config.keep_last]:
            os.remove(artifact)


def load_normal_window_metric(
        path: str,
        probe: str,
        metric: Optional[str] = None) -> NormalWindowMetric:
    """Load and validate one probe metric from a normal-window artifact."""
    if probe in NOTIFY_PROBES:
        metrics = NOTIFY_METRICS
        selected_metric = metric or "duration"
        axes = ("ep_rank",)
    elif probe in COMPLETION_PROBES:
        metrics = COMPLETION_METRICS
        selected_metric = metric or "cost_per_sample"
        axes = (
            ("source_gateway_rank", "destination_gateway_rank")
            if probe == "dispatch_rdma_recv"
            else ("source_rank", "destination_rank")
        )
    else:
        available = ", ".join((*NOTIFY_PROBES, *COMPLETION_PROBES))
        raise ValueError(
            f"unknown normal probe {probe!r}; available probes: {available}")

    if selected_metric not in metrics:
        available = ", ".join(metrics)
        raise ValueError(
            f"probe {probe!r} does not support metric "
            f"{selected_metric!r}; available metrics: {available}")

    suffix, unit = metrics[selected_metric]
    array_name = f"{probe}_{suffix}"
    with np.load(path, allow_pickle=False) as artifact:
        if "metadata_json" not in artifact:
            raise ValueError("normal artifact is missing metadata_json")
        metadata = json.loads(str(artifact["metadata_json"].item()))
        schema_version = metadata.get("artifact_schema_version")
        if schema_version != NORMAL_WINDOW_ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                "unsupported normal artifact schema version: "
                f"{schema_version!r}")
        if array_name not in artifact:
            raise ValueError(
                f"normal artifact is missing metric array {array_name!r}")
        values = np.asarray(artifact[array_name]).copy()

    ep_size = int(metadata.get("ep_size", -1))
    expected_shape = (
        (ep_size,) if probe in NOTIFY_PROBES else (ep_size, ep_size))
    if ep_size < 1 or values.shape != expected_shape:
        raise ValueError(
            f"normal artifact metric {array_name!r} has shape "
            f"{values.shape}, expected {expected_shape}")
    if values.dtype.hasobject:
        raise TypeError(
            f"normal artifact metric {array_name!r} contains objects")

    return NormalWindowMetric(
        probe=probe,
        metric=selected_metric,
        values=values,
        unit=unit,
        axes=axes,
        metadata=metadata,
    )
