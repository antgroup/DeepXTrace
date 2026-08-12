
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
from contextlib import nullcontext
from unittest.mock import MagicMock, call, patch

import numpy as np
import torch

from deepxtrace import diagnose as ds


def _make_diagnose(**attributes):
    diagnose = ds.Diagnose.__new__(ds.Diagnose)
    for name, value in attributes.items():
        setattr(diagnose, name, value)
    return diagnose


class TestDiagnose(unittest.TestCase):
    def setUp(self):
        self.abnormal_row = np.array([
            [934, 1501, 764, 463, 526, 526, 1553, 1102],
            [488, 501, 517, 485, 497, 547, 484, 517],
            [934, 1501, 764, 463, 526, 526, 1553, 1102],
            [19779445, 19779792, 19773172, 493, 19779409, 19779527, 535, 19779431],
            [488, 501, 517, 485, 497, 547, 484, 517],
            [684, 440, 230, 476, 197, 478, 538, 531],
            [488, 501, 517, 485, 497, 547, 484, 517],
            [488, 501, 517, 485, 497, 547, 484, 517],

        ])
        self.abnormal_col = np.array([
            [449, 637, 19776694, 480, 19779137, 487, 466, 411],
            [684, 440, 19751230, 476, 19779054, 478, 538, 531],
            [488, 501, 517, 485, 19779234, 547, 484, 517],
            [1263, 2052, 19757762, 440, 19779484, 476, 2602, 2947],
            [934, 1501, 19776764, 463, 526, 526, 1553, 1102],
            [2343, 1807, 19779054, 486, 19779895, 517, 1979, 2407],
            [445, 792, 19773172, 493, 19779409, 527, 535, 431],
            [477, 663, 19774488, 506, 19779483, 604, 555, 474],
        ])

        self.abnormal_mixed = np.array([
            [449, 637, 19776694, 480, 19779137, 486, 466, 411],
            [684, 440, 19751230, 476, 19779054, 478, 538, 531],
            [488, 501, 517, 485, 19779234, 947, 484, 517],
            [1263, 2052, 19757762, 440, 19779484, 476, 2602, 2947],
            [934, 1501, 19776764, 463, 526, 526, 1553, 1102],
            [2343, 1807, 19779054, 486, 19779895, 517, 1979, 2407],
            [19779445, 19779792, 19773172, 19779493,
                19779409, 19779527, 535, 19779431],
            [477, 663, 19774488, 506, 19779483, 604, 555, 474],
        ])

        self.abnormal_point = np.array([
            [16, 13, 11, 17, 18, 18, 19, 12],
            [10, 19, 11, 18, 16, 16, 16, 13],
            [18, 18, 11, 10, 18, 19, 18, 13],
            [13, 18, 11, 11, 125, 11, 18, 18],
            [14, 20, 11, 14, 14, 16, 18, 16],
            [20, 20, 11, 14, 19, 13, 15, 18],
            [38, 17, 13, 16, 13, 13, 13, 13],
            [15, 17, 12, 18, 13, 13, 15, 14],
        ])

        self.mc2_layered = np.array([
            [169, 537, 530, 294, 173, 128, 139, 140,
                40, 0, 0, 0, 0, 0, 0, 0],
            [1617, 196, 207, 170, 187, 151, 887, 174,
                0, 34, 0, 0, 0, 0, 0, 0],
            [1626, 210, 194, 186, 174, 162, 864, 160,
                0, 0, 31, 0, 0, 0, 0, 0],
            [1635, 324, 341, 186, 178, 153, 866, 169,
                0, 0, 0, 34, 0, 0, 0, 0],
            [1635, 543, 534, 302, 176, 125, 847, 140,
                0, 0, 0, 0, 33, 0, 0, 0],
            [1712, 681, 671, 401, 232, 102, 877, 132,
                0, 0, 0, 0, 0, 37, 0, 0],
            [997, 656, 643, 382, 235, 172, 107, 146, 0,
                0, 0, 0, 0, 0, 42, 0],
            [1918, 941, 931, 652, 448, 314, 1064, 199,
                0, 0, 0, 0, 0, 0, 0, 42],
            [1480, 0, 0, 0, 0, 0, 0, 0, 167, 239, 343,
                154, 148, 150, 155, 143],
            [0, 46, 0, 0, 0, 0, 0, 0, 1599, 169, 237,
                156, 149, 146, 860, 140],
            [0, 0, 48, 0, 0, 0, 0, 0, 1610, 161, 168,
                159, 150, 161, 846, 145],
            [0, 0, 0, 41, 0, 0, 0, 0, 1687, 320, 452,
                82, 139, 166, 875, 136],
            [0, 0, 0, 0, 42, 0, 0, 0, 1802, 481, 616,
                242, 168, 214, 918, 166],
            [0, 0, 0, 0, 0, 35, 0, 0, 1746, 417, 559,
                226, 171, 185, 903, 151],
            [0, 0, 0, 0, 0, 0, 738, 0, 1011, 393, 529,
                171, 150, 162, 176, 154],
            [0, 0, 0, 0, 0, 0, 0, 36, 1866, 555, 693,
                325, 211, 222, 965, 180]
        ])

    def test_diagnose_row(self):
        res = ds.Diagnose.diagnose_matrix(self.abnormal_row)
        self.assertEqual(
            res, {
                'abnormal_cols': [], 'abnormal_rows': [
                    [3, 14833975.5, 7.997677898368585]], 'abnormal_points': []})

    def test_diagnose_col(self):
        res = ds.Diagnose.diagnose_matrix(self.abnormal_col)
        self.assertEqual(res,
                         {'abnormal_cols': [[2,
                                             17298710.125,
                                             3.9984464415004988],
                                            [4,
                                             17307027.75,
                                             4.000368988201534]],
                             'abnormal_rows': [],
                             'abnormal_points': []})

    def test_diagnose_mixed(self):
        res = ds.Diagnose.diagnose_matrix(
            self.abnormal_mixed, thres_col=1.0, thres_row=1.0)
        self.assertEqual(
            res, {
                'abnormal_cols': [
                    [2, 17298710.125, 2.946167089439367], [4, 17307027.75, 2.9475836755813525]], 'abnormal_rows': [
                    [6, 17306350.5, 2.9474683322033255]], 'abnormal_points': []})

    def test_diagnose_point(self):
        res = ds.Diagnose.diagnose_matrix(self.abnormal_point)
        self.assertEqual(
            res, {
                'abnormal_cols': [], 'abnormal_rows': [], 'abnormal_points': [
                    [3, 4, 125, 7.279344854723584]]})

    def test_mc2_layered(self):
        res = ds.Diagnose.diagnose_matrix(
            mat=self.mc2_layered, excluding_zeros=0)
        self.assertEqual(
            res, {
                'abnormal_cols': [
                    [
                        0, 799.3125, 3.2102414457222475]], 'abnormal_rows': [], 'abnormal_points': [
                    [
                        9, 8, 1599, 6.421988986422549], [
                            10, 8, 1610, 6.466167772445468], [
                                11, 8, 1687, 6.775419274605904], [
                                    12, 8, 1802, 7.237288401209152], [
                                        13, 8, 1746, 7.012378217819744], [
                                            15, 8, 1866, 7.494328610797046]]})

        res = ds.Diagnose.diagnose_matrix(
            mat=self.mc2_layered, excluding_zeros=1)
        self.assertEqual(res,
                         {'abnormal_cols': [[0,
                                             799.3125,
                                             3.2102414457222475]],
                          'abnormal_rows': [],
                             'abnormal_points': []})

    def test_process_subgroup_members_and_cpu_group(self):
        group = MagicMock()
        group.size.return_value = 3
        with patch.object(
                ds.dist, "get_global_rank", side_effect=[8, 10, 12]):
            self.assertEqual(
                ds._resolve_group_global_ranks(group), (8, 10, 12))
        with patch.object(ds.dist, "get_global_rank", new=None), \
                patch.object(
                    ds.dist, "get_process_group_ranks",
                    return_value=[8, 10, 12]):
            self.assertEqual(
                ds._resolve_group_global_ranks(group), (8, 10, 12))
        with patch.object(ds.dist, "new_group") as new_group:
            ds._create_cpu_group((8, 10, 12))
        new_group.assert_called_once_with(
            ranks=[8, 10, 12], backend="gloo",
            use_local_synchronization=True)
        with patch.object(
                ds.dist, "new_group", side_effect=TypeError("unsupported")):
            with self.assertRaisesRegex(
                    RuntimeError, "use_local_synchronization") as raised:
                ds._create_cpu_group((8, 10, 12))
        self.assertIsInstance(raised.exception.__cause__, TypeError)

    def test_runtime_config_and_factory_are_environment_driven(self):
        group = MagicMock()
        group.size.return_value = 2

        def gather_same(outputs, value, process_group):
            self.assertIs(process_group, group)
            outputs[:] = [value, value]

        with patch.dict(ds.os.environ, {}, clear=True), \
                patch.object(ds.dist, "all_gather_object",
                             side_effect=gather_same):
            config = ds.DiagnoseRuntimeConfig.from_env()
            diagnose = ds.Diagnose.create_from_env(group)
        self.assertFalse(config.enabled)
        self.assertTrue(config.enable_async)
        self.assertIsNone(diagnose)

        with patch.dict(
                ds.os.environ,
                {
                    "DEEPEP_DIAGNOSE_ENABLE": "yes",
                    "DEEPEP_DIAGNOSE_ASYNC": "off",
                },
                clear=True), \
                patch.object(ds.dist, "all_gather_object",
                             side_effect=gather_same), \
                patch.object(ds.Diagnose, "__init__",
                             return_value=None) as initialize:
            diagnose = ds.Diagnose.create_from_env(
                group,
                enable_ll_diagnose=False,
                enable_normal_diagnose=True,
                snapshot_stream="writer-stream")
        self.assertIsInstance(diagnose, ds.Diagnose)
        initialize.assert_called_once_with(
            group=group,
            interval=20,
            enable_ll_diagnose=False,
            enable_normal_diagnose=True,
            enable_async=False,
            snapshot_stream="writer-stream")

        with patch.dict(
                ds.os.environ,
                {"DEEPEP_DIAGNOSE_ENABLE": "invalid"},
                clear=True):
            with self.assertRaisesRegex(ValueError,
                                        "DEEPEP_DIAGNOSE_ENABLE"):
                ds.DiagnoseRuntimeConfig.from_env()

    def test_factory_rejects_rank_local_runtime_modes(self):
        group = MagicMock()
        group.size.return_value = 2

        def gather_mismatch(outputs, value, process_group):
            outputs[:] = [value, (value[0], not value[1])]

        with patch.dict(
                ds.os.environ,
                {
                    "DEEPEP_DIAGNOSE_ENABLE": "1",
                    "DEEPEP_DIAGNOSE_ASYNC": "1",
                },
                clear=True), \
                patch.object(ds.dist, "all_gather_object",
                             side_effect=gather_mismatch), \
                self.assertRaisesRegex(RuntimeError,
                                       "DEEPEP_DIAGNOSE_ASYNC"):
            ds.Diagnose.create_from_env(group)

    def test_normal_probe_bundles_match_deepep_calls(self):
        diagnose = _make_diagnose(enable_normal_diagnose=True)
        names = (
            "normal_notify_dispatch_full_kernel_duration_ns_stats",
            "normal_notify_dispatch_full_kernel_count_stats",
            "normal_cached_notify_dispatch_full_kernel_duration_ns_stats",
            "normal_cached_notify_dispatch_full_kernel_count_stats",
            "normal_dispatch_final_completion_cost_stats",
            "normal_dispatch_final_completion_sample_count_stats",
            "normal_dispatch_final_completion_token_count_stats",
            "normal_dispatch_rdma_recv_completion_cost_stats",
            "normal_dispatch_rdma_recv_completion_sample_count_stats",
            "normal_dispatch_rdma_recv_completion_token_count_stats",
            "normal_cached_notify_combine_full_kernel_duration_ns_stats",
            "normal_cached_notify_combine_full_kernel_count_stats",
            "normal_combine_logical_recv_completion_cost_stats",
            "normal_combine_logical_recv_completion_sample_count_stats",
            "normal_combine_logical_recv_completion_token_count_stats",
        )
        values = {name: object() for name in names}
        for name, value in values.items():
            setattr(diagnose, name, value)

        self.assertEqual(
            diagnose.get_normal_dispatch_stats_tensor(),
            tuple(values[name] for name in names[:10]))
        self.assertEqual(
            diagnose.get_normal_combine_stats_tensor(),
            tuple(values[name] for name in names[10:]))

        diagnose.enable_normal_diagnose = False
        self.assertIsNone(diagnose.get_normal_dispatch_stats_tensor())
        self.assertIsNone(diagnose.get_normal_combine_stats_tensor())

    def test_unified_start_and_stop_hide_the_schedule(self):
        diagnose = _make_diagnose(enable_async=False)
        diagnose.start_async_diagnose = MagicMock()
        diagnose.stop_async_diagnose = MagicMock()
        self.assertIsNone(diagnose.start())
        self.assertIsNone(diagnose.stop())
        diagnose.start_async_diagnose.assert_not_called()
        diagnose.stop_async_diagnose.assert_not_called()

        diagnose.enable_async = True
        diagnose.start_async_diagnose.return_value = "thread"
        self.assertEqual(diagnose.start(), "thread")
        diagnose.stop()
        diagnose.start_async_diagnose.assert_called_once_with()
        diagnose.stop_async_diagnose.assert_called_once_with()
        with self.assertRaisesRegex(RuntimeError,
                                    "DEEPEP_DIAGNOSE_ASYNC=0"):
            diagnose.diagnose_normal_sync()

    def test_subgroup_gathers_use_global_root_and_mode_group(self):
        for enable_async in (False, True):
            with self.subTest(enable_async=enable_async):
                diagnose = _make_diagnose(
                    rank=0,
                    group_size=2,
                    root_global_rank=8,
                    enable_async=enable_async,
                    group=object(),
                    cpu_group=object(),
                    _snapshot_normal_cumulative_stats_internal=MagicMock(
                        return_value=torch.tensor([1, 2], dtype=torch.int64)),
                    _diagnose_gathered_stats_internal=MagicMock(
                        return_value=[]))
                expected_group = (
                    diagnose.cpu_group if enable_async else diagnose.group)

                def gather_local(tensor, gather_list, group, dst):
                    self.assertEqual(dst, 8)
                    self.assertIs(group, expected_group)
                    for target in gather_list:
                        target.copy_(tensor)

                with patch.object(ds.dist, "gather", side_effect=gather_local), \
                        patch.object(
                            ds.torch.cuda, "is_current_stream_capturing",
                            return_value=False):
                    totals = diagnose._gather_normal_cumulative_totals_internal()
                    diagnose._gather_diagnose_stats_internal([
                        torch.tensor([1, 2], dtype=torch.int64),
                        torch.tensor([3, 4], dtype=torch.int64),
                    ])
                np.testing.assert_array_equal(
                    totals, np.array([[1, 2], [1, 2]], dtype=np.int64))

    def test_async_period_primes_after_warmup_before_collecting(self):
        diagnose = _make_diagnose(
            enable_ll_diagnose=True,
            enable_normal_diagnose=True,
            warm_time=0,
            interval=20,
            stop_diagnose=MagicMock(),
            ll_dispatch_wait_recv_cost_stats=object(),
            ll_combine_wait_recv_cost_stats=object(),
            _gather_diagnose_stats_internal=MagicMock(return_value=[]),
            _reset_ll_stats=MagicMock(),
            _prime_normal_window_internal=MagicMock(),
            _collect_normal_window_internal=MagicMock(return_value=[]))
        diagnose.stop_diagnose.wait.side_effect = [False, False, True]
        diagnose.stop_diagnose.is_set.return_value = False

        diagnose._diagnose_internal()

        diagnose._prime_normal_window_internal.assert_called_once_with()
        diagnose._collect_normal_window_internal.assert_called_once_with()
        self.assertEqual(
            diagnose._gather_diagnose_stats_internal.call_count, 2)

    def test_cumulative_windows_conserve_increments_and_exclude_warmup(self):
        warmup = np.array([[10, 20], [30, 40]], dtype=np.int64)
        first = np.array([[16, 29], [35, 51]], dtype=np.int64)
        second = np.array([[20, 35], [41, 60]], dtype=np.int64)
        diagnose = _make_diagnose(
            rank=0,
            _normal_previous_totals=np.zeros_like(warmup),
            _normal_window_index=0,
            _gather_normal_cumulative_totals_internal=MagicMock(
                side_effect=[warmup, first, second]),
            _diagnose_normal_delta_internal=MagicMock(
                side_effect=lambda delta: [delta.copy()]))

        diagnose._prime_normal_window_internal()
        first_result = diagnose._collect_normal_window_internal()[0]
        second_result = diagnose._collect_normal_window_internal()[0]

        np.testing.assert_array_equal(first_result, first - warmup)
        np.testing.assert_array_equal(second_result, second - first)
        np.testing.assert_array_equal(first_result + second_result, second - warmup)
        self.assertEqual(diagnose._normal_window_index, 2)

    def test_async_snapshot_orders_writer_staging_and_private_d2h(self):
        calls = MagicMock()
        diagnose = _make_diagnose(
            enable_async=True,
            snapshot_stream=calls.writer_stream,
            normal_cumulative_stats=calls.live_counters,
            _normal_snapshot_gpu=calls.gpu_staging,
            _normal_snapshot_staged=calls.staged_event,
            _normal_d2h_stream=calls.d2h_stream,
            _normal_snapshot_cpu=calls.cpu_snapshot,
            _normal_snapshot_ready=calls.ready_event)
        with patch.object(
                ds.torch.cuda, "stream",
                side_effect=lambda _stream: nullcontext()), \
                patch.object(
                    ds.torch.cuda, "is_current_stream_capturing",
                    return_value=False):
            result = diagnose._snapshot_normal_cumulative_stats_internal()

        self.assertIs(result, calls.cpu_snapshot)
        self.assertEqual(calls.mock_calls, [
            call.gpu_staging.copy_(calls.live_counters, non_blocking=True),
            call.staged_event.record(calls.writer_stream),
            call.d2h_stream.wait_event(calls.staged_event),
            call.cpu_snapshot.copy_(calls.gpu_staging, non_blocking=True),
            call.ready_event.record(calls.d2h_stream),
            call.ready_event.synchronize(),
        ])

if __name__ == '__main__':
    unittest.main()
