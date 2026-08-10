import re
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator
from datetime import datetime

from deepxtrace.normal_artifact import (
    COMPLETION_METRICS,
    COMPLETION_PROBES,
    NOTIFY_METRICS,
    NOTIFY_PROBES,
    load_normal_window_metric,
)


NOTIFY_NAMES = (
    "NotifyDispatch",
    "CachedNotifyDispatch",
    "CachedNotifyCombine",
)

PROBE_TITLES = {
    "notify_dispatch": "Notify Dispatch",
    "cached_notify_dispatch": "Cached Notify Dispatch",
    "cached_notify_combine": "Cached Notify Combine",
    "dispatch_final": "Dispatch Final Completion",
    "dispatch_rdma_recv": "Dispatch RDMA Receive Completion",
    "combine_logical_recv": "Combine Logical Receive Completion",
}

ALL_NOTIFY_METRIC = "duration"
ALL_COMPLETION_METRIC = "cost_per_sample"

DEFAULT_MATRIX_FIGSIZE = (15.0, 5.0)
DEFAULT_MATRIX_CELL_RATIO = 1.5
DEFAULT_NOTIFY_FIGSIZE = (15.0, 8.0)
DEFAULT_NOTIFY_CELL_RATIO = 1.4
DEFAULT_DPI = 100
DEFAULT_COLORBAR_PAD = 0.02


def create_optimized_ryg_cmap():
    """Create an optimized Red-Yellow-Green colormap (6-color scale)"""
    colors = [
        (0.00, "#4CAF50"),   # Green
        (0.15, "#81C784"),   # Light Green
        (0.30, "#AED581"),   # Green-Yellow
        (0.45, "#FFF176"),   # Light Yellow
        (0.55, "#FFD54F"),   # Yellow
        (0.70, "#FFB74D"),   # Yellow-Orange
        (0.85, "#FF8A65"),   # Light Red
        (1.00, "#E53935")    # Red
    ]
    return LinearSegmentedColormap.from_list("optimized_ryg", colors)


def create_notify_cmap(metric):
    """Use the existing RYG palette with metric-appropriate direction."""
    cmap = create_optimized_ryg_cmap()
    return cmap.reversed("notify_duration") if metric == 'duration' else cmap


def parse_matrix_data(log_data):
    """Parse matrix data from log string containing bracketed numeric rows."""
    number_sequences = re.findall(r'\[([0-9eE+\-.\s]+)\]', log_data)
    return np.array([list(map(float, seq.split())) for seq in number_sequences])


def calculate_auto_scale_max(matrix):
    """Choose a readable scale maximum from the observed data."""
    finite_values = matrix[np.isfinite(matrix)]
    if finite_values.size == 0:
        raise SystemExit("Error: Heatmap data contains no finite values.")

    observed_max = float(finite_values.max())
    if observed_max <= 0:
        raise SystemExit(
            "Error: Heatmap data must contain at least one positive value.")

    # Leave room above the largest sample so normal variation is not forced
    # across the entire colormap, then round to a readable tick boundary.
    padded_max = observed_max * 1.1
    ticks = MaxNLocator(
        nbins=5,
        steps=[1, 2, 2.5, 5, 10]).tick_values(0.0, padded_max)
    return float(ticks[-1])


def calculate_nonzero_scale_min(matrix):
    """Use the smallest finite positive value as the matrix scale minimum."""
    positive_values = matrix[np.isfinite(matrix) & (matrix > 0)]
    if positive_values.size == 0:
        raise SystemExit(
            "Error: Heatmap data must contain at least one positive value.")
    return float(positive_values.min())


def calculate_log_scale_ticks(value_min, value_max, count=5):
    """Return raw-value ticks spaced evenly on a logarithmic color scale."""
    return np.geomspace(value_min, value_max, num=count)


def format_raw_colorbar_value(value, _position):
    """Format Completion colorbar ticks as raw values, not log values."""
    return f"{value:.2e}"


def resolve_heatmap_layout(
        layout,
        is_notify,
        figsize=None,
        cell_ratio=None,
        dpi=None):
    """Resolve the stable default layout or an explicitly custom layout."""
    default_figsize = (
        DEFAULT_NOTIFY_FIGSIZE
        if is_notify else DEFAULT_MATRIX_FIGSIZE)
    default_cell_ratio = (
        DEFAULT_NOTIFY_CELL_RATIO
        if is_notify else DEFAULT_MATRIX_CELL_RATIO)

    if layout == 'default':
        if figsize is not None or cell_ratio is not None or dpi is not None:
            raise SystemExit(
                "Error: --figsize, --cell_ratio, and --dpi require "
                "--layout custom; the default layout is fixed.")
        return default_figsize, default_cell_ratio, DEFAULT_DPI

    if layout != 'custom':
        raise SystemExit(f"Error: Unknown heatmap layout '{layout}'.")
    return (
        tuple(figsize) if figsize is not None else default_figsize,
        cell_ratio if cell_ratio is not None else default_cell_ratio,
        dpi if dpi is not None else DEFAULT_DPI,
    )


def read_log_file(file_path):
    """Read content from specified log file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        raise SystemExit(f"Error: File not found - {file_path}")
    except Exception as e:
        raise SystemExit(f"Error reading file: {str(e)}")


def plot_deepxtrace_heatmap(
        matrix,
        title="DeepXTrace Heatmap",
        figsize=DEFAULT_MATRIX_FIGSIZE,
        dpi=DEFAULT_DPI,
        output_format='png',
        cell_ratio=DEFAULT_MATRIX_CELL_RATIO,
        output_file=None,
        x_label=None,
        y_label=None):
    """
    Generate a deepxtrace heatmap

    Args:
        matrix: Input 2D numpy array
        title: Chart title (default: "DeepXTrace Heatmap")
        figsize: Base figure size (will be scaled by cell_ratio)
        dpi: Output resolution in dots per inch (default: 100)
        output_format: Output file format (default: 'png')
        cell_ratio: Cell size scaling factor (default: 1.5)
        output_file: Output path (default: deepxtrace.<format>)
        x_label: Optional x-axis label
        y_label: Optional y-axis label
    """
    # Calculate adjusted figure size based on matrix dimensions
    rows, cols = matrix.shape
    adjusted_figsize = (figsize[0] * cell_ratio * (cols / 10),
                        figsize[1] * cell_ratio * (rows / 10))

    # Configure vector output settings
    plt.figure(figsize=adjusted_figsize)
    plt.rcParams.update({
        'svg.fonttype': 'none',
        'pdf.fonttype': 42
    })

    # Create colormap and normalize data
    cmap = create_optimized_ryg_cmap()
    cmap.set_bad("#F2F2F2")
    zero_or_invalid = ~np.isfinite(matrix) | (matrix <= 0)
    value_min = calculate_nonzero_scale_min(matrix)
    value_max = calculate_auto_scale_max(matrix)
    norm = LogNorm(vmin=value_min, vmax=value_max)
    colorbar_ticks = calculate_log_scale_ticks(value_min, value_max)
    print(
        f"Matrix color scale: {value_min:g} .. "
        f"{value_max:g} (observed max {float(matrix.max()):g})")

    # Dynamic annotation size based on cell size
    annot_size = max(8, min(20, 10 * cell_ratio))

    # Generate heatmap
    ax = sns.heatmap(
        matrix,
        mask=zero_or_invalid,
        cmap=cmap,
        norm=norm,
        annot=matrix,
        fmt='.2e',
        linewidths=0.5,
        linecolor="white",
        annot_kws={
            "size": annot_size,
            "color": "black"
        },
        cbar_kws={
            "format": FuncFormatter(format_raw_colorbar_value),
            "ticks": colorbar_ticks,
            "shrink": 0.8,
            "pad": DEFAULT_COLORBAR_PAD
        }
    )

    # Configure labels and title
    ax.set_title(title, fontsize=16 * cell_ratio, pad=20, fontweight='bold')
    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)
    plt.xticks(fontsize=10 * cell_ratio, rotation=45)
    plt.yticks(fontsize=10 * cell_ratio)

    # Colorbar customization
    cbar = ax.collections[0].colorbar
    cbar.minorticks_off()
    cbar.ax.tick_params(labelsize=10 * cell_ratio)

    # Save output
    output_file = output_file or f"deepxtrace.{output_format}"
    print(
        f"Saving started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    plt.savefig(
        output_file,
        format=output_format,
        bbox_inches='tight',
        dpi=dpi)
    print(
        f"Saving completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    plt.close()


def plot_notify_heatmap(
        matrix,
        metric='duration',
        probe_names=NOTIFY_NAMES,
        unit='ns',
        title="DeepXTrace Notify Heatmap",
        figsize=DEFAULT_NOTIFY_FIGSIZE,
        dpi=DEFAULT_DPI,
        output_format='png',
        cell_ratio=DEFAULT_NOTIFY_CELL_RATIO,
        output_file=None):
    """Generate notify heatmaps with automatic per-probe linear scales."""
    if matrix.shape[1] != len(probe_names):
        raise SystemExit(
            f"Error: Expected {len(probe_names)} notify columns, "
            f"got {matrix.shape[1]}.")

    figure, axes = plt.subplots(
        1,
        len(probe_names),
        figsize=(figsize[0] * cell_ratio, figsize[1] * cell_ratio),
        constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    cmap = create_notify_cmap(metric)
    annot_size = max(8, min(20, 10 * cell_ratio))

    for index, (axis, name) in enumerate(zip(axes, probe_names)):
        values = matrix[:, index:index + 1]
        value_max = calculate_auto_scale_max(values)
        norm = plt.Normalize(vmin=0.0, vmax=value_max)
        print(f"{name} color scale: 0 .. {value_max:g} {unit}")
        heatmap = sns.heatmap(
            values,
            ax=axis,
            cmap=cmap,
            norm=norm,
            annot=values,
            fmt='.2e',
            linewidths=0.5,
            linecolor="white",
            annot_kws={"size": annot_size, "color": "black"},
            cbar_kws={
                "label": f"{metric.replace('_', ' ').title()} ({unit})",
                "format": FuncFormatter(format_raw_colorbar_value),
                "shrink": 0.8,
                "pad": DEFAULT_COLORBAR_PAD
            })
        for label, value in zip(axis.texts, values.flat):
            red, green, blue, _ = cmap(norm(value))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            label.set_color("white" if luminance < 0.45 else "black")
        axis.set_title(name, fontsize=12 * cell_ratio, fontweight='bold')
        axis.set_xlabel("")
        axis.set_ylabel("EP Rank")
        axis.set_xticks([])
        axis.set_yticklabels(range(matrix.shape[0]), rotation=0)
        heatmap.collections[0].colorbar.ax.tick_params(
            labelsize=8 * cell_ratio)

    figure.suptitle(
        title, fontsize=16 * cell_ratio, fontweight='bold')
    output_file = output_file or (
        f"deepxtrace_notify_{metric}.{output_format}")
    print(
        f"Saving started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    figure.savefig(
        output_file,
        format=output_format,
        bbox_inches='tight',
        dpi=dpi)
    print(
        f"Saving completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}")
    plt.close(figure)


def render_normal_artifact_metric(
        artifact_metric,
        *,
        title,
        output_file,
        layout,
        figsize,
        cell_ratio,
        dpi,
        output_format):
    """Render one already-loaded metric from a normal-window artifact."""
    if artifact_metric.probe in NOTIFY_PROBES:
        resolved_figsize, resolved_cell_ratio, resolved_dpi = (
            resolve_heatmap_layout(
                layout,
                is_notify=True,
                figsize=figsize,
                cell_ratio=cell_ratio,
                dpi=dpi))
        plot_notify_heatmap(
            matrix=artifact_metric.values.reshape(-1, 1),
            metric=artifact_metric.metric,
            probe_names=(PROBE_TITLES[artifact_metric.probe],),
            unit=artifact_metric.unit,
            title=title,
            figsize=resolved_figsize,
            dpi=resolved_dpi,
            output_format=output_format,
            cell_ratio=resolved_cell_ratio,
            output_file=output_file)
        return

    resolved_figsize, resolved_cell_ratio, resolved_dpi = (
        resolve_heatmap_layout(
            layout,
            is_notify=False,
            figsize=figsize,
            cell_ratio=cell_ratio,
            dpi=dpi))
    plot_deepxtrace_heatmap(
        matrix=artifact_metric.values,
        title=title,
        figsize=resolved_figsize,
        dpi=resolved_dpi,
        output_format=output_format,
        cell_ratio=resolved_cell_ratio,
        output_file=output_file,
        x_label=artifact_metric.axes[1].replace('_', ' ').title(),
        y_label=artifact_metric.axes[0].replace('_', ' ').title())


def render_all_normal_artifact(args):
    """Render the standard four-chart normal-mode set into one directory."""
    notify_metric = args.notify_metric or ALL_NOTIFY_METRIC
    completion_metric = args.metric or ALL_COMPLETION_METRIC
    if notify_metric not in NOTIFY_METRICS:
        raise SystemExit(
            f"Error: --notify_metric {notify_metric!r} is not available "
            "for structured Notify probes.")
    if completion_metric not in COMPLETION_METRICS:
        available = ", ".join(COMPLETION_METRICS)
        raise SystemExit(
            f"Error: --metric {completion_metric!r} is not available for "
            f"Completion probes; choose one of: {available}.")

    try:
        notify_metrics = [
            load_normal_window_metric(
                args.input_file, probe, notify_metric)
            for probe in NOTIFY_PROBES
        ]
        completion_metrics = [
            load_normal_window_metric(
                args.input_file, probe, completion_metric)
            for probe in COMPLETION_PROBES
        ]
    except (OSError, TypeError, ValueError) as error:
        raise SystemExit(f"Error reading normal artifact: {error}")

    notify_units = {metric.unit for metric in notify_metrics}
    if len(notify_units) != 1:
        raise SystemExit(
            "Error: Notify metrics use inconsistent units and cannot be "
            "combined into one three-panel heatmap.")

    os.makedirs(args.output_dir, exist_ok=True)
    artifact_name = os.path.splitext(
        os.path.basename(args.input_file))[0]
    window_index = notify_metrics[0].metadata.get("window_index")
    notify_metric_title = notify_metric.replace('_', ' ').title()
    title_prefix = f"{args.title} — " if args.title else ""
    notify_output = os.path.join(
        args.output_dir,
        f"{artifact_name}_notify_{notify_metric}.{args.format}")

    notify_figsize, notify_cell_ratio, notify_dpi = resolve_heatmap_layout(
        args.layout,
        is_notify=True,
        figsize=args.figsize,
        cell_ratio=args.cell_ratio,
        dpi=args.dpi)
    plot_notify_heatmap(
        matrix=np.column_stack(
            [metric.values for metric in notify_metrics]),
        metric=notify_metric,
        probe_names=tuple(PROBE_TITLES[probe] for probe in NOTIFY_PROBES),
        unit=notify_metrics[0].unit,
        title=(
            f"{title_prefix}Notify Full-Kernel {notify_metric_title} "
            f"(Window {window_index})"),
        figsize=notify_figsize,
        dpi=notify_dpi,
        output_format=args.format,
        cell_ratio=notify_cell_ratio,
        output_file=notify_output)

    output_files = [notify_output]
    for artifact_metric in completion_metrics:
        output_file = os.path.join(
            args.output_dir,
            f"{artifact_name}_{artifact_metric.probe}_"
            f"{artifact_metric.metric}.{args.format}")
        metric_title = artifact_metric.metric.replace('_', ' ').title()
        metric_window = artifact_metric.metadata.get("window_index")
        render_normal_artifact_metric(
            artifact_metric,
            title=(
                f"{title_prefix}{PROBE_TITLES[artifact_metric.probe]} — "
                f"{metric_title} [{artifact_metric.unit}] "
                f"(Window {metric_window})"),
            output_file=output_file,
            layout=args.layout,
            figsize=args.figsize,
            cell_ratio=args.cell_ratio,
            dpi=args.dpi,
            output_format=args.format)
        output_files.append(output_file)

    print(
        f"Generated {len(output_files)} heatmaps in "
        f"{os.path.abspath(args.output_dir)}")
    return output_files


def main():
    """Command line interface for DeepXTrace heatmap"""
    parser = argparse.ArgumentParser(
        description='Generate DeepXTrace heatmap visualization from log file',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        'input_file',
        help='Path to log file containing matrix data')
    parser.add_argument(
        '--title',
        help='Chart title; structured artifacts derive one when omitted')
    parser.add_argument(
        '--layout',
        choices=['default', 'custom'],
        default='default',
        help='Stable default layout, or explicit custom sizing')
    parser.add_argument(
        '--figsize',
        nargs=2,
        type=float,
        help='Custom base figure dimensions; requires --layout custom')
    parser.add_argument(
        '--dpi',
        type=int,
        help='Custom output resolution; requires --layout custom')
    parser.add_argument(
        '--format',
        default='png',
        choices=[
            'png',
            'svg',
            'pdf'],
        help='Output file format')
    parser.add_argument(
        '--cell_ratio',
        type=float,
        help='Custom cell size scaling factor; requires --layout custom')
    parser.add_argument(
        '--notify_metric',
        choices=['duration', 'lateness'],
        default='duration',
        help='Notify metric for structured artifact batch rendering')
    parser.add_argument(
        '--probe',
        choices=[*NOTIFY_PROBES, *COMPLETION_PROBES],
        help='Probe to read from a structured .npz normal-window artifact')
    parser.add_argument(
        '--all',
        action='store_true',
        help='Render the standard Normal set from one .npz artifact: one '
             'three-panel Notify heatmap and three Completion heatmaps')
    parser.add_argument(
        '--output-dir',
        help='Output directory for --all; filenames include the artifact name')
    parser.add_argument(
        '--metric',
        choices=sorted({*NOTIFY_METRICS, *COMPLETION_METRICS}),
        help='Metric to read from a structured .npz artifact; with --all this '
             'selects the Completion metric (default: cost_per_sample)')
    parser.add_argument(
        '--output',
        help='Output file path')

    args = parser.parse_args()

    if args.all and not args.input_file.lower().endswith('.npz'):
        raise SystemExit(
            "Error: --all requires a structured .npz normal-window artifact.")
    if args.output_dir is not None and not args.all:
        raise SystemExit("Error: --output-dir requires --all.")

    if args.input_file.lower().endswith('.npz'):
        if args.all:
            if args.output_dir is None:
                raise SystemExit("Error: --all requires --output-dir.")
            if args.probe is not None:
                raise SystemExit("Error: --probe cannot be used with --all.")
            if args.output is not None:
                raise SystemExit("Error: --output cannot be used with --all.")
            render_all_normal_artifact(args)
            return

        if args.probe is None:
            raise SystemExit(
                "Error: choose --probe for one heatmap, or use --all "
                "--output-dir DIR for the standard four-chart set.")
        try:
            artifact_metric = load_normal_window_metric(
                args.input_file, args.probe, args.metric)
        except (OSError, TypeError, ValueError) as error:
            raise SystemExit(f"Error reading normal artifact: {error}")

        window_index = artifact_metric.metadata.get("window_index")
        metric_title = artifact_metric.metric.replace('_', ' ').title()
        unit_suffix = (
            ""
            if artifact_metric.probe in NOTIFY_PROBES
            else f" [{artifact_metric.unit}]")
        title = args.title or (
            f"{PROBE_TITLES[artifact_metric.probe]} — {metric_title}"
            f"{unit_suffix} "
            f"(Window {window_index})")
        output_file = args.output
        if output_file is None:
            artifact_name = os.path.splitext(
                os.path.basename(args.input_file))[0]
            output_file = (
                f"{artifact_name}_{artifact_metric.probe}_"
                f"{artifact_metric.metric}.{args.format}")

        render_normal_artifact_metric(
            artifact_metric,
            title=title,
            output_file=output_file,
            layout=args.layout,
            figsize=args.figsize,
            cell_ratio=args.cell_ratio,
            dpi=args.dpi,
            output_format=args.format)
        return

    # Read and process data
    log_content = read_log_file(args.input_file)
    data_matrix = parse_matrix_data(log_content)
    if data_matrix.size == 0:
        raise SystemExit(
            f"Error: No matrix data found in '{args.input_file}'.")

    output_file = args.output
    title = args.title or "DeepXTrace Heatmap"

    # Generate visualization
    figsize, cell_ratio, dpi = resolve_heatmap_layout(
        args.layout,
        is_notify=False,
        figsize=args.figsize,
        cell_ratio=args.cell_ratio,
        dpi=args.dpi)
    plot_deepxtrace_heatmap(
        matrix=data_matrix,
        title=title,
        figsize=figsize,
        dpi=dpi,
        output_format=args.format,
        cell_ratio=cell_ratio,
        output_file=output_file)


if __name__ == "__main__":
    main()
