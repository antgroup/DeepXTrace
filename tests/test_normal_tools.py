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

import importlib.util
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from deepxtrace.normal_artifact import (
    NormalExportConfig,
    NormalWindowExporter,
    load_normal_window_metric,
)


def _load_heatmap_tool():
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.use = MagicMock()
    matplotlib.pyplot = MagicMock()
    colors = types.ModuleType("matplotlib.colors")
    colors.LinearSegmentedColormap = MagicMock()
    colors.LogNorm = MagicMock()
    ticker = types.ModuleType("matplotlib.ticker")
    ticker.FuncFormatter = MagicMock()
    ticker.MaxNLocator = MagicMock()
    seaborn = types.ModuleType("seaborn")
    seaborn.heatmap = MagicMock()
    tool_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "tools",
        "deepxtrace_heatmap.py")
    specification = importlib.util.spec_from_file_location(
        "deepxtrace_heatmap_under_test", tool_path)
    module = importlib.util.module_from_spec(specification)
    with patch.dict(sys.modules, {
            "matplotlib": matplotlib,
            "matplotlib.pyplot": matplotlib.pyplot,
            "matplotlib.colors": colors,
            "matplotlib.ticker": ticker,
            "seaborn": seaborn,
    }):
        specification.loader.exec_module(module)
    return module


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

    def test_empty_heatmap_scales_use_renderable_defaults(self):
        tool = _load_heatmap_tool()
        for matrix in (np.zeros((2, 2)), np.full((2, 2), np.nan)):
            self.assertEqual(tool.calculate_auto_scale_max(matrix), 1.0)
            self.assertEqual(tool.calculate_nonzero_scale_min(matrix), 0.1)

    def test_heatmap_renders_selected_probe(self):
        tool = _load_heatmap_tool()
        matrix = np.array([[100.0, 200.0], [300.0, 400.0]])
        with tempfile.TemporaryDirectory() as directory:
            artifact = self._export(
                directory,
                {"dispatch_final_cost_per_sample_cycles": matrix},
                window_index=3)
            output = os.path.join(directory, "dispatch.png")
            with patch.object(tool, "plot_deepxtrace_heatmap") as plot, \
                    patch.object(sys, "argv", [
                        "deepxtrace_heatmap.py",
                        artifact,
                        "--probe", "dispatch_final",
                        "--metric", "cost_per_sample",
                        "--output", output,
                    ]):
                tool.main()

        np.testing.assert_array_equal(plot.call_args.kwargs["matrix"], matrix)
        self.assertEqual(plot.call_args.kwargs["output_file"], output)
        self.assertEqual(
            plot.call_args.kwargs["x_label"], "Destination Rank")
        self.assertIn("Window 3", plot.call_args.kwargs["title"])
        self.assertIn("[cycles/sample]", plot.call_args.kwargs["title"])

    def test_heatmap_renders_all_probes(self):
        tool = _load_heatmap_tool()
        notify = {
            probe: np.array([index + 1.0, index + 2.0])
            for index, probe in enumerate(tool.NOTIFY_PROBES)
        }
        completion = {
            probe: np.full((2, 2), index + 10.0)
            for index, probe in enumerate(tool.COMPLETION_PROBES)
        }
        arrays = {
            f"{probe}_duration_ns": values
            for probe, values in notify.items()
        }
        arrays.update({
            f"{probe}_cost_per_sample_cycles": values
            for probe, values in completion.items()
        })

        with tempfile.TemporaryDirectory() as directory:
            artifact = self._export(directory, arrays, window_index=5)
            output_directory = os.path.join(directory, "heatmaps")
            with patch.object(tool, "plot_notify_heatmap") as notify_plot, \
                    patch.object(
                        tool, "plot_deepxtrace_heatmap") as completion_plot, \
                    patch.object(sys, "argv", [
                        "deepxtrace_heatmap.py",
                        artifact,
                        "--all",
                        "--output-dir", output_directory,
                    ]):
                tool.main()

        self.assertEqual(notify_plot.call_count, 1)
        np.testing.assert_array_equal(
            notify_plot.call_args.kwargs["matrix"],
            np.column_stack([
                notify[probe] for probe in tool.NOTIFY_PROBES
            ]))
        self.assertEqual(completion_plot.call_count, 3)
        rendered = {
            os.path.basename(item.kwargs["output_file"]): item.kwargs["matrix"]
            for item in completion_plot.call_args_list
        }
        for probe, matrix in completion.items():
            np.testing.assert_array_equal(
                rendered[
                    f"normal_window_test_000005_{probe}_cost_per_sample.png"],
                matrix)


if __name__ == "__main__":
    unittest.main()
