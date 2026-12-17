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


"""Integration test for the group-rank handling of `Diagnose`.

Simulates a training topology where the EP groups do NOT all contain the
global rank 0 (world_size=4, two EP groups: {0, 1} and {2, 3}). With the
old hardcoded `src=0` / `dst=0` / `new_group(ranks=range(group_size))`
implementation every rank of the second group crashed with
"ValueError: Global rank 0 is not part of group" at `Diagnose.__init__`.

Requires 4 GPUs on one node (the EP group must be NCCL: `Diagnose` puts
its broadcast buffer on CUDA and gloo groups reject CUDA tensors):

    torchrun --nproc_per_node 4 tests/test_diagnose_dist.py

or via pytest:  pytest tests/test_diagnose_dist.py
"""

import json
import os
import tempfile
import unittest

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Two EP groups: {0, 1} and {2, 3}. The second one has no global rank 0
# inside, i.e. it is the minimal reproduction of the 512-GPU EP=8 case.
GROUP_RANKS = [[0, 1], [2, 3]]
WORLD_SIZE = 4


def _worker(rank: int, init_file: str, out_file: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD_SIZE)

    from deepxtrace import diagnose as ds

    # Every rank picks the EP group it belongs to. `use_local_synchronization`
    # semantics: only the group members enter the creation call, and the group
    # name is hashed from the rank list (no collision across EP groups).
    my_ranks = next(r for r in GROUP_RANKS if rank in r)
    group = dist.new_group(ranks=my_ranks, use_local_synchronization=True)

    os.environ["DEEPEP_DIAGNOSE_LOG_PATH"] = tempfile.mkdtemp()
    os.environ["DEEPEP_DIAGNOSE_ENABLE"] = "1"

    d = ds.Diagnose(
        group=group,
        interval=1,
        enable_ll_diagnose=True,
        enable_normal_diagnose=False,
        enable_async=True)   # async mode exercises the gloo cpu_group

    record = {
        "rank": rank,
        "group_rank": d.rank,
        "leader_global_rank": d.group_leader_global_rank,
        "instance_id": str(d.get_instance_id()),
        "cpu_group_size": d.cpu_group.size(),
    }

    # Fill the stats with rank-identifiable values, so the gathered data can
    # be checked row by row: the correct member set, the correct group-rank
    # order, and no contamination from the other EP group. All-zero stats
    # (e.g. right after init) would pass a length-only check even if the
    # member set or the row order were wrong.
    d.ll_dispatch_wait_recv_cost_stats.fill_(rank + 1)          # global rank
    d.ll_combine_wait_recv_cost_stats.fill_((rank + 1) * 10)

    # Async path: gather over the gloo cpu_group (`dst` used to be 0, and the
    # group members used to be `range(group_size)`).
    res_async = d._gather_diagnose_stats_internal(
        [d.ll_dispatch_wait_recv_cost_stats,
         d.ll_combine_wait_recv_cost_stats])
    record["async_gather_on_leader"] = (
        len(res_async) == 2 if d.rank == 0 else res_async == [])
    if d.rank == 0:
        # gather_tensor[g] = (dispatch_vec, combine_vec) of group rank g
        record["async_gather_rows"] = [
            [t[0].tolist(), t[1].tolist()] for t in d.gather_tensor]

    # Sync path: a separate enable_async=False instance, where the gather goes
    # over the NCCL EP group with CUDA tensors (`dst` used to be 0). Do NOT
    # toggle enable_async on the instance above: its gather_tensor was created
    # on CPU for the gloo path.
    d_sync = ds.Diagnose(
        group=group,
        interval=1,
        enable_ll_diagnose=True,
        enable_normal_diagnose=False,
        enable_async=False)
    # Same rank-identifiable values as the async instance above.
    d_sync.ll_dispatch_wait_recv_cost_stats.fill_(rank + 1)
    d_sync.ll_combine_wait_recv_cost_stats.fill_((rank + 1) * 10)
    res_sync = d_sync.diagnose_ll_sync(diagnose_step=1)
    record["sync_gather_on_leader"] = (
        len(res_sync) == 2 if d_sync.rank == 0 else res_sync == [])
    if d_sync.rank == 0:
        record["sync_gather_rows"] = [
            [t[0].cpu().tolist(), t[1].cpu().tolist()]
            for t in d_sync.gather_tensor]

    dist.barrier(group=group)
    dist.destroy_process_group()

    with open(out_file, "a") as f:
        f.write(json.dumps(record) + "\n")


@unittest.skipUnless(HAS_TORCH, "torch is required")
class TestDiagnoseSubGroup(unittest.TestCase):
    def setUp(self):
        if not (torch.cuda.is_available()
                and torch.cuda.device_count() >= WORLD_SIZE):
            self.skipTest(
                f"requires {WORLD_SIZE} CUDA devices on one node: "
                "the EP group must be NCCL because Diagnose broadcasts "
                "CUDA tensors")

    def test_sub_group_diagnose(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_file = os.path.join(tmp, "init")
            out_file = os.path.join(tmp, "out.jsonl")
            mp.spawn(
                _worker,
                args=(init_file, out_file),
                nprocs=WORLD_SIZE,
                join=True)

            with open(out_file) as f:
                records = [json.loads(line) for line in f]
            self.assertEqual(len(records), WORLD_SIZE)
            by_rank = {r["rank"]: r for r in records}

            for ranks, leader in ((GROUP_RANKS[0], 0), (GROUP_RANKS[1], 2)):
                # The leader address is the global rank of group-rank 0,
                # not the world-rank 0.
                for i, r in enumerate(sorted(ranks)):
                    rec = by_rank[r]
                    self.assertEqual(rec["group_rank"], i)
                    self.assertEqual(rec["leader_global_rank"], leader)
                    self.assertEqual(rec["cpu_group_size"], len(ranks))
                    self.assertTrue(rec["async_gather_on_leader"])
                    self.assertTrue(rec["sync_gather_on_leader"])

                # Row-by-row check of the gathered data on the leader: row g
                # must be the constant-filled vectors of the group-rank-g
                # member, proving the member set, the group-rank order and no
                # cross-group contamination in the gathered matrix.
                expected_rows = [
                    [[g + 1] * len(ranks), [(g + 1) * 10] * len(ranks)]
                    for g in sorted(ranks)]
                self.assertEqual(
                    by_rank[leader]["async_gather_rows"], expected_rows)
                self.assertEqual(
                    by_rank[leader]["sync_gather_rows"], expected_rows)
                print(f"leader(global {leader}) gathered rows: "
                      f"{by_rank[leader]['async_gather_rows']}")

            # All members of a group share the same broadcast instance id,
            # and the two groups get different ids (per-group diagnose).
            self.assertEqual(
                by_rank[0]["instance_id"], by_rank[1]["instance_id"])
            self.assertEqual(
                by_rank[2]["instance_id"], by_rank[3]["instance_id"])
            self.assertNotEqual(
                by_rank[0]["instance_id"], by_rank[2]["instance_id"])


if __name__ == "__main__":
    unittest.main()
