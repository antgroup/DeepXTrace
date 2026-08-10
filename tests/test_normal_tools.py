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

import tempfile
import unittest

import numpy as np

from deepxtrace.normal_artifact import (
    NormalExportConfig,
    NormalWindowExporter,
    load_normal_window_metric,
)


class TestNormalTools(unittest.TestCase):

    @staticmethod
    def _export(directory, arrays, window_index=1):
        return NormalWindowExporter(NormalExportConfig(
            enabled=True, path=directory)).export(
                instance_id="test",
                ep_size=2,
                window_index=window_index,
                arrays=arrays)

    def test_artifact_round_trip(self):
        notify = np.array([1_000.0, 2_000.0])
        completion = np.array([[100.0, 200.0], [300.0, 400.0]])
        with tempfile.TemporaryDirectory() as directory:
            path = self._export(directory, {
                "notify_dispatch_duration_ns": notify,
                "dispatch_final_cost_per_sample_cycles": completion,
            }, window_index=3)
            notify_metric = load_normal_window_metric(
                path, "notify_dispatch", "duration")
            completion_metric = load_normal_window_metric(
                path, "dispatch_final", "cost_per_sample")

        np.testing.assert_array_equal(notify_metric.values, notify)
        self.assertEqual(notify_metric.axes, ("ep_rank",))
        self.assertEqual(notify_metric.unit, "ns")
        np.testing.assert_array_equal(completion_metric.values, completion)
        self.assertEqual(
            completion_metric.axes,
            ("source_rank", "destination_rank"))
        self.assertEqual(completion_metric.unit, "cycles/sample")
        self.assertEqual(completion_metric.metadata["window_index"], 3)


if __name__ == "__main__":
    unittest.main()
