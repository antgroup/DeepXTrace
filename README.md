# DeepXTrace

DeepXTrace is a lightweight diagnostic tool designed to efficiently and precisely locate slow ranks in MoE-based distributed environments through instrumentation of communication libraries (e.g., [DeepEP for GPU](https://github.com/deepseek-ai/DeepEP), [MC2 for NPU](https://gitcode.com/cann/ops-transformer)). It is composed of two core components: *MoE COMM Metrics Probe* and *DeepXTrace Metrics Analysis*.

DeepXTrace supports diagnosis of various slowdown scenarios, including:

* *Comp-Slow*: Slowdown caused by sender-side issues, such as uneven computation (e.g., Attention/MoE) that delays `send` communication operators.
* *Mixed-Slow*: Slowdown caused by receiver-side issues, such as uneven computation (e.g., Attention/MoE) that triggers early `recv` communication operators on GPUs, or hotspot experts that cause network Incast.
* *Comm-Slow*: Slowdown caused by the communication path between the sender and receiver (e.g., communication link issues).


![slow](figures/slow.png)

DeepXTrace automatically collects communication diagnostic metrics for Dispatch/Combine operators across all ranks, while constructing a latency matrix `M` of size `N×N` on `Rank 0` from aggregated metrics (where `Mij` represents the delay of `rank_i` waiting for `rank_j`). In the `EP16` scenario, the matrix is color-coded according to latency magnitude, and the visualization reveals a positive correlation between latency and communication topology, where color gradients (green → yellow → red) indicate ascending latency levels.

The following figure shows the latency matrix for the Dispatch operator's token reception delays across ranks. The elevated values in Rank 4's column suggest a computational bottleneck on `Rank 4`.

![dispatch](figures/dispatch.png)

The following figure shows the latency matrix for the Combine operator's token reception delays across ranks. No anomalies in columns, rows, or individual data points were detected, confirming the absence of anomalies in the Combine operator's communication throughout the monitoring period.

![combine](figures/combine.png)

For performance analysis, use the **[DeepXTrace Heatmap Visualization Tool](tools/README.md)** to visualize communication bottlenecks.

##  MoE-COMM-Metrics-Probe

A low-overhead module for measuring critical diagnostic indicators during MoE communication. Supported Implementations:
   - **DeepEP (GPU)**: Integrated metrics probe via [DeepEP Diagnose PR #311](https://github.com/deepseek-ai/DeepEP/pull/311)
   - **MC2 (NPU)**: Native instrumentation through [MC2 Diagnose PR #288](https://gitcode.com/cann/ops-transformer/pull/288). See also [Ascend and DeepXTrace Blog](https://mp.weixin.qq.com/s/AaZ3pgM-brWw8-DMxS54Wg)

## DeepXTrace-Metrics-Analysis

A cross-platform analysis module that identifies slow-rank bottlenecks across GPU/NPU clusters through metric processing.

### Build
```shell
python setup.py bdist_wheel
```

### Example use in DeepEP Low-Latency (LL) mode

DeepXTrace implements two diagnostic modes: synchronous for maximum accuracy and asynchronous for higher performance, as illustrated in the sample code below.

```python
from deep_ep import Buffer
from deepxtrace import diagnose as ds

_buffer: Optional[Buffer] = None
_diagnose: Optional[ds.Diagnose] = None

def get_buffer(group: dist.ProcessGroup, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int) -> Buffer:
    global _buffer
    num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank, hidden, group.size(), num_experts)
    if _buffer is None or _buffer.group != group or not _buffer.low_latency_mode or _buffer.num_rdma_bytes < num_rdma_bytes:
        assert num_experts % group.size() == 0
        _buffer = Buffer(group, 0, num_rdma_bytes, low_latency_mode=True, num_qps_per_rank=num_experts // group.size())
    return _buffer

# Initialize the diagnostic instance.
def get_diagnose(group: dist.ProcessGroup, enable_async: bool) -> ds.Diagnose:
    global _diagnose
    if _diagnose is None or _diagnose.group != group:
        _diagnose = ds.Diagnose(group = group, enable_async = enable_async)
        # Start the asynchronous diagnosis thread which will periodically perform diagnosis.
        if enable_async:
            _diagnose.start_async_diagnose()
    return _diagnose

# An example of synchronous diagnostic mode.
def diagnose_deepep_sync_mode(hidden_states: torch.Tensor, topk_idx: torch.Tensor, num_max_dispatch_tokens_per_rank: int, num_experts: int, group: dist.ProcessGroup):
        global _diagnose
        # get the diagnose object
        _diagnose = get_diagnose(group = group, enable_async = False)
        # Get the LL dispatch stats tensor.
        dispatch_wait_recv_cost_stats = _diagnose.get_stats_ll_stats_tensor()[0]
        _buffer.low_latency_dispatch(hidden_states, topk_idx, num_max_dispatch_tokens_per_rank, num_experts,
                                     dispatch_wait_recv_cost_stats=dispatch_wait_recv_cost_stats,
                                     use_fp8=True)
        # Get the LL combine stats tensor.
        combine_wait_recv_cost_stats = _diagnose.get_stats_ll_stats_tensor()[1]
        _buffer.low_latency_combine(hidden_states, topk_idx, topk_weights, handle, use_logfmt=use_logfmt,
                                    combine_wait_recv_cost_stats=combine_wait_recv_cost_stats)

        # Perform synchronous diagnosis for low latency (LL) DeepEP mode.
        # Set to perform a diagnosis every 100 steps.
        diagnose_res = _diagnose.diagnose_ll_sync(diagnose_step = 100)
        # Note: diagnosis results will be gathered to rank0.
        if rank == 0:
            print(diagnose_res)

# An example of asynchronous diagnostic mode.
def diagnose_deepep_async_mode(hidden_states: torch.Tensor, topk_idx: torch.Tensor, num_max_dispatch_tokens_per_rank: int, num_experts: int, group: dist.ProcessGroup):
        global _diagnose
        # Note: In asynchronous mode, the diagnostic results will be periodically output in the
        #       background diagnostic thread of rank0.
        # Get the diagnose object.
        _diagnose = get_diagnose(group = group, enable_async = True)

        # Get the LL dispatch stats tensor.
        dispatch_wait_recv_cost_stats = _diagnose.get_stats_ll_stats_tensor()[0]
        _buffer.low_latency_dispatch(hidden_states, topk_idx, num_max_dispatch_tokens_per_rank, num_experts,
                                     dispatch_wait_recv_cost_stats=dispatch_wait_recv_cost_stats,
                                     use_fp8=True)
        # Get the LL combine stats tensor.
        combine_wait_recv_cost_stats = _diagnose.get_stats_ll_stats_tensor()[1]
        _buffer.low_latency_combine(hidden_states, topk_idx, topk_weights, handle, use_logfmt=use_logfmt,
                                    combine_wait_recv_cost_stats=combine_wait_recv_cost_stats)
```

### Example use in DeepEP Normal mode

Normal mode collects Notify, Dispatch Completion, and Combine Completion
metrics. Initialize `Diagnose` with the EP process group and the DeepEP
communication stream, then pass the returned probe tensor bundles to the
corresponding Normal Dispatch and Combine calls.

Diagnosis is disabled by default. All ranks in the EP group must use the same
configuration:

```shell
export DEEPEP_DIAGNOSE_ENABLE=1
# 1: periodic asynchronous collection; 0: caller-driven synchronous collection.
export DEEPEP_DIAGNOSE_ASYNC=1
```

```python
import deep_ep
from deepxtrace import diagnose as ds

buffer = deep_ep.Buffer(group, num_nvl_bytes, num_rdma_bytes)
diagnose = ds.Diagnose.create_from_env(
    group=group,
    enable_ll_diagnose=False,
    enable_normal_diagnose=True,
    snapshot_stream=buffer.get_comm_stream(),
)

dispatch_stats = None
combine_stats = None
if diagnose is not None:
    dispatch_stats = diagnose.get_normal_dispatch_stats_tensor()
    combine_stats = diagnose.get_normal_combine_stats_tensor()
    diagnose.start()

# Pass the bundles on every corresponding communication call.
recv_x, recv_topk_idx, recv_topk_weights, recv_counts, handle, event = \
    buffer.dispatch(..., normal_dispatch_stats=dispatch_stats)
combined_x, combined_weights, event = \
    buffer.combine(..., normal_combine_stats=combine_stats)

if diagnose is not None and not diagnose.enable_async:
    # All EP ranks must call this at the same logical step.
    diagnose.diagnose_normal_sync()

# Stop DeepXTrace before destroying the DeepEP buffer.
if diagnose is not None:
    diagnose.stop()
```

The Dispatch bundle contains the non-cached/cached Notify counters and the
Dispatch Completion counters. The Combine bundle contains the cached Notify
and Combine Completion counters. Applications must pass both bundles without
unpacking or reordering them. Notify timer scratch remains private to DeepEP.

Normal mode supports two collection schedules:

- synchronous collection takes a stable GPU snapshot and gathers it through
  the original NCCL EP group when all ranks call
  `Diagnose.diagnose_normal_sync()` at the same logical step;
- asynchronous collection snapshots cumulative counters in order on the
  DeepEP communication stream, copies the stable snapshot to CPU on a private
  CUDA stream, and gathers it through a matching Gloo group.

Global completion slowdown compares each probe with its recent normal-window
history. The defaults can be adjusted when the collection cadence or expected
workload stability differs:

```shell
# Normal windows required before enabling the historical comparison.
export DEEPEP_DIAGNOSE_NORMAL_HISTORY_MIN_WINDOWS=3
# Maximum normal windows retained per probe.
export DEEPEP_DIAGNOSE_NORMAL_HISTORY_WINDOWS=16
# Current/history-median ratio that reports a global slowdown.
export DEEPEP_DIAGNOSE_NORMAL_GLOBAL_SLOWDOWN_RATIO=1.3
```

Set `DEEPEP_DIAGNOSE_LOG_DETAILS=1` to emit all six probe details, complete
Notify duration vectors, and the raw `cost_sum_cycles`, `sample_count`, and
`token_count` matrices. Completion matrices use `[src_rank][dst_rank]`
orientation.

Structured Normal-window export is optional and disabled by default:

```shell
export DEEPEP_DIAGNOSE_NORMAL_EXPORT=1
export DEEPEP_DIAGNOSE_NORMAL_EXPORT_PATH=/tmp/deepxtrace
export DEEPEP_DIAGNOSE_NORMAL_EXPORT_EVERY=1
export DEEPEP_DIAGNOSE_NORMAL_EXPORT_KEEP=10
```

Generate the Notify chart and three Completion heatmaps from one exported
window:

```shell
PYTHONPATH=src python3 tools/deepxtrace_heatmap.py \
    /tmp/deepxtrace/normal_window_<instance>_000001.npz \
    --all \
    --output-dir /tmp/deepxtrace/heatmaps
```

Normal mode uses structured `.npz` artifacts. The legacy text parser is
retained only for LL matrix logs.
