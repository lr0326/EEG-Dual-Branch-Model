"""Bind a prepared 15-minute negative segment to a verified preictal fold."""

from pathlib import Path

from EEG_eval.prediction_protocol import file_identity, validate_timeline


INTERICTAL_CLOCK = "seconds_from_val_interictal_segment_start"


def with_ordered_interictal(timeline):
    if (timeline["step_sec"] != 5 or timeline["clip_duration_sec"] != 5
            or timeline["sample_rate_hz"] != 256):
        raise ValueError("val_interictal arrays require a 256 Hz timeline with 5-second windows and steps")
    fold = timeline["outer_fold_id"]
    positive = timeline["array_files"]["preictal"]
    negative = Path(positive["path"]).with_name(f"val_interictal{fold}.npy")
    count = 180
    offset = count - timeline["interictal_count"]
    segment = {
        "phase": "interictal", "record_id": negative.name, "source_file": str(negative),
        "clock": INTERICTAL_CLOCK, "sample_indices": list(range(count)),
        "window_start_sec": list(range(0, 900, 5)),
        "window_end_sec": list(range(5, 905, 5)),
    }
    segments = [segment]
    for original in timeline["segments"]:
        if original["phase"] == "preictal":
            segments.append({**original, "sample_indices": [index + offset for index in original["sample_indices"]]})
    updated = {
        **timeline,
        "interictal_count": count,
        "interictal_source": "val_interictal",
        "array_files": {"interictal": file_identity(negative), "preictal": positive},
        "segments": segments,
        "membership_policy": "ordered 15-minute val_interictal segment; original preictal rows and timestamps",
    }
    validate_timeline(updated, count, updated["preictal_count"])
    return updated


def with_ordered_stft(timeline):
    fold = timeline["outer_fold_id"]
    files = timeline["array_files"]
    base = Path(files["preictal"]["path"]).parent
    return {**timeline, "array_files": {
        **files,
        "interictal_stft": file_identity(base / f"val_interictal_stft{fold}.npy"),
        "preictal_stft": file_identity(base / f"preictal_stft{fold}.npy"),
    }}
