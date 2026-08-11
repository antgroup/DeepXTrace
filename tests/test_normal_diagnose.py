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

import unittest
from unittest.mock import patch

import numpy as np

from deepxtrace.normal_diagnose import (
    NormalDiagnoseConfig,
    NormalDiagnoser,
)


def _completion_evidence(
        probe,
        *,
        global_ratio=None,
        source=(),
        destination=(),
        points=(),
        blocks=(),
        gateway=False,
        status=None):
    row_key = "source_gateways" if gateway else "source_rows"
    column_key = (
        "destination_gateways" if gateway else "destination_columns")
    point_key = "edges" if gateway else "points"
    anomalies = {
        "global": (
            {"slowdown_ratio": global_ratio}
            if global_ratio is not None else None),
        row_key: [{"rank": rank} for rank in source],
        column_key: [{"rank": rank} for rank in destination],
        point_key: [
            {"src_rank": src_rank, "dst_rank": dst_rank}
            for src_rank, dst_rank in points
        ],
    }
    if not gateway:
        anomalies["blocks"] = [
            {"src_node": src_node, "dst_node": dst_node}
            for src_node, dst_node in blocks
        ]
    has_anomaly = bool(
        global_ratio is not None or source or destination or points or blocks)
    return {
        "kind": "gateway_completion" if gateway else "dense_completion",
        "probe": probe,
        "status": status or ("anomaly" if has_anomaly else "ok"),
        "anomalies": anomalies,
    }


def _notify_evidence(probe, ranks=()):
    return {
        "kind": "notify",
        "probe": probe,
        "status": "anomaly" if ranks else "ok",
        "late_ranks": [{"rank": rank} for rank in ranks],
    }


class TestNormalDiagnoser(unittest.TestCase):

    def setUp(self):
        self.config = NormalDiagnoseConfig(
            notify_duration_ratio=0.60,
            axis_slowdown_ratio=1.25,
            point_slowdown_ratio=2.0,
        )
        self.diagnoser = NormalDiagnoser(self.config)

    def test_config_reads_global_history_policy_from_env(self):
        with patch.dict("os.environ", {
                "DEEPEP_DIAGNOSE_NORMAL_HISTORY_MIN_WINDOWS": "4",
                "DEEPEP_DIAGNOSE_NORMAL_HISTORY_WINDOWS": "24",
                "DEEPEP_DIAGNOSE_NORMAL_GLOBAL_SLOWDOWN_RATIO": "1.5",
        }):
            config = NormalDiagnoseConfig.from_env()

        self.assertEqual(config.history_min_windows, 4)
        self.assertEqual(config.history_windows, 24)
        self.assertEqual(config.global_slowdown_ratio, 1.5)

    def test_configurable_global_history_policy_is_applied(self):
        config = NormalDiagnoseConfig(
            history_min_windows=1,
            history_windows=1,
            global_slowdown_ratio=1.5,
        )

        rolling = NormalDiagnoser(config)
        self._diagnose_completion(
            "dispatch_final", np.full((4, 4), 100.0), diagnoser=rolling)
        self._diagnose_completion(
            "dispatch_final", np.full((4, 4), 140.0), diagnoser=rolling)
        result = self._diagnose_completion(
            "dispatch_final", np.full((4, 4), 200.0), diagnoser=rolling)
        self.assertIsNone(result["anomalies"]["global"])

        threshold = NormalDiagnoser(config)
        self._diagnose_completion(
            "dispatch_final", np.full((4, 4), 100.0), diagnoser=threshold)
        result = self._diagnose_completion(
            "dispatch_final", np.full((4, 4), 160.0), diagnoser=threshold)
        self.assertAlmostEqual(
            result["anomalies"]["global"]["slowdown_ratio"], 1.6)

    def _diagnose_completion(
            self,
            probe,
            latency,
            *,
            samples=None,
            diagnoser=None):
        latency = np.asarray(latency, dtype=np.float64)
        samples = (
            np.full(latency.shape, 10, dtype=np.int64)
            if samples is None else np.asarray(samples, dtype=np.int64))
        tokens = samples * 100
        return (diagnoser or self.diagnoser).diagnose_completion(
            probe, latency * samples, samples, tokens)

    def test_notify_detects_late_arrival_without_flagging_jitter(self):
        cases = (
            (np.array([100_000.0] * 7 + [30_000.0]), "anomaly", [7]),
            (np.arange(100_000, 92_000, -1_000), "ok", []),
        )
        for duration, expected_status, expected_ranks in cases:
            with self.subTest(status=expected_status):
                counts = np.full(duration.shape, 8)
                result = self.diagnoser.diagnose_notify(
                    "notify_dispatch", duration * counts, counts)
                self.assertEqual(result["status"], expected_status)
                self.assertEqual(
                    [item["rank"] for item in result["late_ranks"]],
                    expected_ranks)

    def test_notify_rejects_zero_reference(self):
        result = self.diagnoser.diagnose_notify(
            "notify_dispatch", np.zeros(8), np.ones(8))
        self.assertEqual(result["status"], "insufficient_data")
        self.assertEqual(result["late_ranks"], [])
        self.assertTrue(np.isfinite(
            result["metrics"]["duration_ratio"]).all())

    def test_dense_completion_localizes_axes_and_points(self):
        base = np.full((8, 8), 100.0)
        cases = (
            ("source_rows", (3, slice(None)), 1.26, [3]),
            ("destination_columns", (slice(None), 5), 1.26, [5]),
            ("points", (2, 6), 5.0, [(2, 6)]),
        )
        for anomaly_key, location, ratio, expected in cases:
            with self.subTest(anomaly=anomaly_key):
                latency = base.copy()
                latency[location] *= ratio
                result = self._diagnose_completion("dispatch_final", latency)
                values = result["anomalies"][anomaly_key]
                actual = (
                    [(item["src_rank"], item["dst_rank"])
                     for item in values]
                    if anomaly_key == "points" else
                    [item["rank"] for item in values])
                self.assertEqual(actual, expected)

        below_threshold = base.copy()
        below_threshold[3, :] *= 1.24
        self.assertEqual(
            self._diagnose_completion(
                "dispatch_final", below_threshold)["status"],
            "ok")

    def test_node_blocks_keep_intra_and_inter_node_paths_separate(self):
        node_ids = np.array([0] * 4 + [1] * 4)
        intra = node_ids[:, None] == node_ids[None, :]
        latency = np.where(intra, 100.0, 200.0)
        diagnoser = NormalDiagnoser(self.config, node_ids=node_ids)
        self.assertEqual(
            self._diagnose_completion(
                "dispatch_final", latency, diagnoser=diagnoser)["status"],
            "ok")

        latency[np.ix_(node_ids == 0, node_ids == 1)] *= 1.5
        result = self._diagnose_completion(
            "dispatch_final", latency, diagnoser=diagnoser)
        self.assertEqual(
            [(item["src_node"], item["dst_node"])
             for item in result["anomalies"]["blocks"]],
            [(0, 1)])

    def test_historical_baseline_distinguishes_global_and_local_slowdown(self):
        node_ids = np.array([0] * 8 + [1] * 8)
        intra = node_ids[:, None] == node_ids[None, :]
        baseline = np.where(intra, 100.0, 200.0)
        diagnoser = NormalDiagnoser(self.config, node_ids=node_ids)
        for _ in range(3):
            self._diagnose_completion(
                "dispatch_final", baseline, diagnoser=diagnoser)

        global_result = self._diagnose_completion(
            "dispatch_final", baseline * 1.6, diagnoser=diagnoser)
        self.assertAlmostEqual(
            global_result["anomalies"]["global"]["slowdown_ratio"], 1.6)

        local = baseline.copy()
        local[3, :] *= 2.2
        local_result = self._diagnose_completion(
            "dispatch_final", local, diagnoser=diagnoser)
        self.assertIsNone(local_result["anomalies"]["global"])
        self.assertEqual(
            [item["rank"]
             for item in local_result["anomalies"]["source_rows"]],
            [3])

    def test_gateway_masks_zeros_and_localizes_edge_or_axis(self):
        samples = np.zeros((8, 8), dtype=np.int64)
        for source in range(8):
            samples[source, source] = 10
            samples[source, (source + 1) % 8] = 10
        base = np.where(samples > 0, 100.0, 0.0)
        cases = (
            (((2, 3),), [], [(2, 3)]),
            (((2, 2), (2, 3)), [2], []),
        )
        for slow_edges, expected_sources, expected_edges in cases:
            with self.subTest(edges=slow_edges):
                latency = base.copy()
                for edge in slow_edges:
                    latency[edge] = 500.0
                result = self._diagnose_completion(
                    "dispatch_rdma_recv", latency, samples=samples)
                self.assertEqual(
                    [item["rank"] for item in
                     result["anomalies"]["source_gateways"]],
                    expected_sources)
                self.assertEqual(
                    [(item["src_rank"], item["dst_rank"])
                     for item in result["anomalies"]["edges"]],
                    expected_edges)

        sparse_samples = np.zeros((8, 8), dtype=np.int64)
        sparse_samples[2, 3] = 10
        self.assertEqual(
            self._diagnose_completion(
                "dispatch_rdma_recv",
                np.where(sparse_samples > 0, 100.0, 0.0),
                samples=sparse_samples)["status"],
            "insufficient_data")

    def test_evidence_correlation_classifies_supported_incidents(self):
        normal_completion = [
            _completion_evidence("dispatch_final"),
            _completion_evidence("dispatch_rdma_recv", gateway=True),
            _completion_evidence("combine_logical_recv"),
        ]
        cases = (
            ("notify_dispatch", "forward", "dispatch"),
            ("cached_notify_dispatch", "backward", "dispatch"),
            ("cached_notify_combine", "mixed", "combine"),
        )
        for probe, phase, stage in cases:
            with self.subTest(probe=probe):
                result = self.diagnoser.correlate(
                    [_notify_evidence(probe, [9])], normal_completion)
                self.assertIn({
                    "classification": "pre_stage_arrival_skew",
                    "phase": phase,
                    "stage": stage,
                    "ranks": [9],
                    "evidence": [probe],
                }, result["incidents"])

        blocked = self.diagnoser.correlate(
            [_notify_evidence("notify_dispatch", [9])],
            [
                _completion_evidence("dispatch_final", source=[9]),
                normal_completion[1],
                normal_completion[2],
            ])
        self.assertNotIn(
            "pre_stage_arrival_skew",
            [item["classification"] for item in blocked["incidents"]])

        correlation_cases = (
            (
                "global",
                [_notify_evidence("notify_dispatch", [9])],
                [
                    _completion_evidence(
                        "dispatch_final", global_ratio=1.5),
                    _completion_evidence(
                        "dispatch_rdma_recv",
                        global_ratio=1.4,
                        gateway=True),
                    _completion_evidence(
                        "combine_logical_recv", global_ratio=1.6),
                ],
                "global_data_path_slowdown",
                {"type": "ep_group"},
            ),
            (
                "token_owner",
                [],
                [
                    _completion_evidence("dispatch_final", source=[0, 1]),
                    _completion_evidence(
                        "dispatch_rdma_recv", source=[0], gateway=True),
                    _completion_evidence(
                        "combine_logical_recv", destination=[0, 1]),
                ],
                "localized_data_path_slowdown",
                {"token_owner_ranks": [0, 1]},
            ),
            (
                "unmatched",
                [_notify_evidence("notify_dispatch", [9])],
                [
                    _completion_evidence(
                        "dispatch_final", destination=[9]),
                    _completion_evidence("combine_logical_recv"),
                ],
                "unclassified",
                None,
            ),
            ("ok", [], normal_completion, None, None),
        )
        for name, notify, completion, classification, scope in \
                correlation_cases:
            with self.subTest(correlation=name):
                result = self.diagnoser.correlate(notify, completion)
                actual = [
                    item["classification"] for item in result["incidents"]]
                self.assertEqual(actual, [] if classification is None else [
                    classification])
                if scope is not None:
                    incident = result["incidents"][0]
                    for key, expected in scope.items():
                        self.assertEqual(incident["scope"][key], expected)


if __name__ == "__main__":
    unittest.main()
