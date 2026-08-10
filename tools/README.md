# DeepXTrace Heatmap Visualization Tool

## Overview

A Python tool for generating professional heatmap visualizations from matrix data in log files. The tool transforms numerical matrices into color-coded heatmaps with optimized Red-Yellow-Green colormaps, designed specifically for analyzing `DeepXTrace` performance data.

## Features

- **Automatic Data Parsing**: Extracts matrix data from log files with bracketed number sequences
- **Stable Default Layout**:
  - Matrix heatmaps use the report-compatible `15×5`, `cell_ratio=1.5`
  - Notify heatmaps use the report-compatible `15×8`, `cell_ratio=1.4`
  - Notify colorbars use explicit values in one shared unit without offsets
  - Size and DPI overrides require an explicit `--layout custom`
- **Customizable Heatmaps**:
  - Adjustable cell sizes and figure dimensions in custom layout mode
  - Logarithmic color normalization with raw-value labels
  - Optimized color gradients
- **Multiple Output Formats**: PNG, SVG, and PDF support
- **Command Line Interface**: Easy parameter configuration

## Installation

1. Install required packages:
```bash
pip install numpy matplotlib seaborn
```

## Usage

### Normal mode structured artifact

Generate the standard Normal-mode chart set from one window artifact:

```bash
PYTHONPATH=src python3 tools/deepxtrace_heatmap.py \
    normal_window_ep16_000001.npz \
    --all \
    --output-dir heatmaps
```

This writes four files whose names begin with the input artifact name:

- one three-panel Notify `duration` heatmap;
- Dispatch final `cost_per_sample`;
- Dispatch RDMA receive `cost_per_sample`;
- Combine logical receive `cost_per_sample`.

Use `--notify_metric lateness` to replace the Notify metric. Use
`--metric cost_sum`, `sample_count`, or `token_count` to replace the
Completion metric for all three Completion heatmaps.

Generate only one Normal-mode heatmap:

```bash
PYTHONPATH=src python3 tools/deepxtrace_heatmap.py \
    normal_window_ep16_000001.npz \
    --probe dispatch_rdma_recv \
    --metric cost_per_sample \
    --output dispatch_rdma_recv.png
```

### Layout presets

`--layout default` is the stable compatibility preset and is selected when
`--layout` is omitted. It does not change how data is sampled or aggregated.
It fixes:

- matrix heatmaps at base size `15×5`, `cell_ratio=1.5`, `dpi=100`;
- Notify heatmaps at base size `15×8`, `cell_ratio=1.4`, `dpi=100`.

`--layout custom` only changes rendering geometry. It enables `--figsize`,
`--cell_ratio`, and `--dpi`; it does not change the metric, color scale, or
diagnosis semantics.

### LL / legacy text log

### Basic Command
```bash
python deepxtrace_heatmap.py diagnose_dispatch.log
```

### Advanced Options
```bash
python deepxtrace_heatmap.py diagnose_dispatch.log \
    --layout custom \
    --title "DeepXTrace Heatmap" \
    --format png \
    --dpi 100 \
    --cell_ratio 1.5 \
    --figsize 15 5
```

### Parameters
| Option | Description | Default |
|--------|-------------|---------|
| `input_file` | Path to log file containing matrix data | (required) |
| `--title` | Chart title | "DeepXTrace Heatmap" |
| `--layout` | Stable `default` layout or `custom` | default |
| `--figsize` | Custom figure dimensions; requires custom layout | layout default |
| `--dpi` | Custom output resolution; requires custom layout | 100 |
| `--format` | Output format (png/svg/pdf) | png |
| `--cell_ratio` | Custom cell scaling; requires custom layout | layout default |
| `--probe` | One probe from a Normal `.npz` artifact | none |
| `--metric` | Metric for one probe, or all Completion probes with `--all` | probe default |
| `--all` | Generate one three-panel Notify and three Completion heatmaps | false |
| `--output-dir` | Batch output directory; requires `--all` | none |
| `--notify_metric` | Notify metric for Normal `--all` | duration |
| `--output` | Output path for a single heatmap | derived |

## Input Format Requirements

The tool expects log files containing `Dispatch` or `Combine` matrix data in the format:
```
[2025-09-15T16:28:53.686] rank=0 [41531961 110335835 86107580 66367570 7394516487 98864659 77445251 83158442 661173744 770990417 970651331 1169696858 1110225921 1032652403 783432874 1155882777]
[2025-09-15T16:28:53.686] rank=1 [238740255 44996389 59882080 55664704 7165950075 76972836 46228924 65718587 571526423 492956401 801280801 1005671232 890904524 856512359 645929682 1019591766]
[2025-09-15T16:28:53.686] rank=2 [334435436 167234535 48214685 64726500 7409136415 90471583 91946181 126393132 891398915 1039890608 505038755 732687145 861932621 800339974 758561470 1188180120]
[2025-09-15T16:28:53.686] rank=3 [333948126 193223167 76447652 42300825 7471848921 101749092 104491778 129574131 889977106 1112178809 635445546 802803027 1094816878 990583677 724634976 1277006859]
[2025-09-15T16:28:53.686] rank=4 [100322219 32604154 33821149 38549804 32906157 29526787 38683107 37435256 435736846 480513292 426603806 524358342 292624239 278059628 402173854 594915314]
[2025-09-15T16:28:53.686] rank=5 [357043256 181453132 80758999 85291294 7421443739 47244226 101571583 139173328 1117259847 1145205954 1057410524 1054152722 775299941 739947553 795537480 1331416100]
[2025-09-15T16:28:53.686] rank=6 [286975496 143404539 73738186 74395532 7345611673 80474587 50972258 90921435 983307617 1120489524 959253168 1021143468 1082499244 1037776426 500807147 731176052]
[2025-09-15T16:28:53.686] rank=7 [272805187 133017886 81167908 69928315 7385227225 91787438 51592459 46642463 1131431597 1215421329 1025774657 1161148723 1198908837 1111222567 567439642 820164593]
[2025-09-15T16:28:53.687] rank=8 [1799244931 1771427418 2212721381 2090795111 9843399347 1965307726 2060629937 2074112772 39992397 266559760 139867889 97612777 118900793 116220731 91414986 238706645]
[2025-09-15T16:28:53.687] rank=9 [1655414065 1563369384 2004001325 2046794620 9466103677 1794375577 1984338541 1878764904 49502256 38868860 59274616 87844533 58301901 61592595 51137090 106170129]
[2025-09-15T16:28:53.687] rank=10 [2336093851 2339507252 1636766194 1522743922 9353982466 1957680714 1988800417 2103018849 51456460 185387265 32788842 84941066 76972510 61175827 48398104 118321085]
[2025-09-15T16:28:53.687] rank=11 [2156833560 1995330881 1362533786 1335285470 9443024486 1685807693 1963716577 1805817033 52988364 262352327 152314429 38867029 103545888 107679854 90689823 200138055]
[2025-09-15T16:28:53.687] rank=12 [2368770810 2292785024 2096036713 2102136846 9080616395 1264586861 1966938351 2086225412 51896783 204759212 84471768 81382103 44806234 67152460 53543548 147589323]
[2025-09-15T16:28:53.687] rank=13 [2164995975 2264660786 1982838357 1770655686 9150062570 1295758258 2390980304 1981308765 55147228 220554850 91599022 80561623 77043566 34885826 54259055 145230411]
[2025-09-15T16:28:53.687] rank=14 [2456859557 2510109469 2142689581 2142342775 9878097124 2081236339 1819146021 1604522354 94422658 282214121 146647879 149147296 133236986 122706675 42262969 192291189]
[2025-09-15T16:28:53.687] rank=15 [2132370530 2132035034 1867821603 1745528175 9137695724 1703905141 1214731393 1334805808 32792273 155791509 72087392 66934753 47560512 72614190 55974055 47041973]
```

## Output Example

![Sample Heatmap](../figures/deepxtrace.png)
