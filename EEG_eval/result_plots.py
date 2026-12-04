"""Plot the held-out test probabilities and the emitted alarms for each checkpoint."""

from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


ALARM_STYLES = {
    "true_preictal": ("#168441", "^", "True alarm"),
    "false_interictal": ("#9237a6", "x", "Interictal false alarm"),
    "early_preictal": ("#a45700", "<", "Early alarm"),
    "late_preictal": ("#9c1936", ">", "Late alarm"),
    "duplicate_preictal": ("#5b6470", "D", "Duplicate alarm"),
}


def _test_figure(title, probability, prepared_segments, threshold, alarms, persistence_second):
    figure = Figure(figsize=(11, 4.7), dpi=150)
    ax = figure.add_subplot(1, 1, 1)
    probability = np.asarray(probability, dtype=float).reshape(-1)
    display_times = np.empty(len(probability))
    times, raw_scores, smooth_scores = [], [], []
    elapsed = 0.0
    phase_ranges = {}
    for phase in ("interictal", "preictal"):
        phase_start = elapsed
        for segment, smoothed in prepared_segments:
            if segment["phase"] != phase:
                continue
            indices = segment["sample_indices"]
            end_seconds = np.asarray(segment["window_end_sec"], dtype=float)
            # Join the segments for display while retaining the evaluator's resets.
            x = (elapsed + end_seconds - segment["window_start_sec"][0]) / 60
            display_times[indices] = x
            times.append(np.r_[x, np.nan])
            raw_scores.append(np.r_[probability[indices], np.nan])
            smooth_scores.append(np.r_[smoothed, np.nan])
            elapsed += end_seconds[-1] - segment["window_start_sec"][0]
        phase_ranges[phase] = (phase_start / 60, elapsed / 60)

    boundary, finish = phase_ranges["preictal"]
    ax.axvspan(boundary, finish, color="#f5e8d5", alpha=0.5, zorder=0)
    ax.axvline(boundary, color="#8a8a8a", linewidth=1, zorder=1)
    x = np.concatenate(times)
    ax.plot(x, np.concatenate(raw_scores), color="#2474b5", alpha=0.7, linewidth=1.05, label="Raw probability")
    ax.plot(x, np.concatenate(smooth_scores), color="#d12d28", linewidth=2, label="Smoothed probability")
    ax.axhline(threshold, color="#242424", linestyle="--", linewidth=1.2,
               label=f"Threshold {threshold:.4g}")
    alarms_by_class = defaultdict(list)
    for event in alarms:
        alarms_by_class[event["classification"]].append((display_times[event["sample_index"]], event["probability"]))
    for classification, points in alarms_by_class.items():
        color, marker, label = ALARM_STYLES[classification]
        xs, ys = zip(*points)
        ax.scatter(xs, ys, c=color, marker=marker, s=65, linewidths=1.6, zorder=5, label=label)

    for phase, (start, end) in phase_ranges.items():
        ax.text((start + end) / 2, 1.03, phase.capitalize(), ha="center", va="bottom",
                color="#4e5359", fontsize=10, transform=ax.get_xaxis_transform())
    ax.set(xlim=(0, finish), ylim=(-0.04, 1.07), xlabel="Elapsed test segment time (min)",
           ylabel="Model output probability", yticks=np.linspace(0, 1, 6))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax.grid(axis="y", color="#d8dde2", linewidth=0.65)
    ax.set_axisbelow(True)
    figure.suptitle(f"{title} | Persistence {persistence_second:g} s", x=0.085, ha="left", fontsize=12)
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), fontsize=9,
                  frameon=False, bbox_to_anchor=(0.5, 0.01))
    figure.subplots_adjust(left=0.085, right=0.98, bottom=0.23, top=0.83)
    return figure


def _save_png(path, figure):
    temporary_path = None
    try:
        # Replace the final file only after Agg has written the complete image.
        with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as stream:
            temporary_path = Path(stream.name)
            FigureCanvasAgg(figure).print_png(stream)
        temporary_path.replace(path)
    finally:
        figure.clear()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def save_checkpoint_plots(output_dir, identity, probability, prepared_segments, threshold, alarms, persistence_second):
    """Write one test timeline PNG with the checkpoint's calibrated alarms."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "{patient_id}_test{outer_test_id}_val{inner_val_id}".format(**identity)
    title = "{dataset} | {model} | Patient {patient_id} | Test {outer_test_id} | Val {inner_val_id}".format(**identity)
    figure = _test_figure(title, probability, prepared_segments, threshold, alarms, persistence_second)
    _save_png(output_dir / f"patient{suffix}.png", figure)
