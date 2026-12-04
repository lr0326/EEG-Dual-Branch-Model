"""Causal, segment-aware seizure-prediction evaluation shared by train and test."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PROTOCOL_VERSION = "causal-interictal-v2"
DEFAULT_PATIENTS = (1, 2, 3, 4, 5, 6)
DEFAULT_MODELS = ("Dual_Branch_Net", "STS_HGCN_AL", "TA_STS_ConvNet", "LMA-EEGNet", "Three_tower_transformer")
# Existing checkpoints use these directory names.
MODEL_ALIASES = {
    "Dual_Branch_Net": "Dual_Branch_Net_V8",
    "STS_HGCN_AL": "STS_HGCN",
    "LMA-EEGNet": "LMA_EEGNet",
}
SUPPORTED_MODELS = DEFAULT_MODELS
_DISPLAY_NAMES = {value: key for key, value in MODEL_ALIASES.items()}
DUAL_BRANCH_MODELS = frozenset(("Dual_Branch_Net", "Dual_Branch_Net_V8"))


@dataclass(frozen=True)
class PredictionProtocol:
    moving_average_length: int = 15
    persistence_sec: float = 5.0
    sph_sec: float = 5.0
    sop_sec: float = 900.0
    refractory_sec: float = 905.0
    th_min: float = 0.05
    th_max: float = 0.95
    th_step: float = 0.05
    max_fpr_per_hour: float = 0.2

    def __post_init__(self):
        numeric = [value for key, value in asdict(self).items() if key != "moving_average_length"]
        if not all(math.isfinite(value) for value in numeric):
            raise ValueError("Protocol parameters must be finite")
        if self.moving_average_length < 1 or int(self.moving_average_length) != self.moving_average_length:
            raise ValueError("moving_average_length must be a positive integer")
        if self.persistence_sec <= 0 or self.sph_sec < 0 or self.sop_sec <= 0 or self.refractory_sec < 0:
            raise ValueError("Invalid persistence, SPH, SOP, or refractory duration")
        if not 0 <= self.th_min <= self.th_max <= 1 or self.th_step <= 0 or self.max_fpr_per_hour < 0:
            raise ValueError("Invalid validation threshold grid or FPR limit")

    def metadata(self):
        return {
            "protocol_version": PROTOCOL_VERSION,
            **asdict(self),
            "smoothing": "causal trailing mean; partial history at each segment start",
            "alarm_timestamp": "input-window end; compute latency reported separately",
            "false_positive_policy": "all emitted alarms in interictal test segments",
            "fpr_denominator": "union of full interictal input-window intervals; refractory time retained",
            "matching_policy": "first valid preictal alarm; SPH lower endpoint inclusive, SOP upper endpoint exclusive",
            "segment_policy": "reset smoothing, persistence, run state and refractory at each gap or record boundary",
        }


def canonical_model_name(name):
    return MODEL_ALIASES.get(name, name)


def model_display_name(name):
    """Accept historical checkpoint names in command-line model selections."""
    return _DISPLAY_NAMES.get(name, name)


def unique_model_names(names):
    """Keep the first report label for each distinct checkpoint model."""
    labels = {}
    for name in names:
        labels.setdefault(canonical_model_name(name), name)
    return list(labels.values())


def is_dual_branch_model(name):
    return canonical_model_name(name) in DUAL_BRANCH_MODELS


def file_identity(path):
    """Bind caches and time maps to an exact file size and modification time."""
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def resolve_identity(identity):
    path = Path(identity["path"])
    if path.is_absolute():
        return identity
    return {**identity, "path": str((Path(__file__).resolve().parents[1] / path).resolve())}


def annotation_source_identity(path):
    """Keep frozen HH label provenance independent of its replacement CLI."""
    from EEG_eval.hh_annotations import frozen_hh_annotation_identity
    frozen = frozen_hh_annotation_identity(path)
    return frozen if frozen is not None else file_identity(path)



def json_digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def causal_mean(values, window_size):
    values = np.asarray(values, dtype=float).reshape(-1)
    if int(window_size) != window_size or window_size < 1:
        raise ValueError("Smoothing window must be a positive integer")
    if not np.all(np.isfinite(values)):
        raise ValueError("Prediction probabilities must be finite")
    if not len(values):
        return values.copy()
    positions = np.arange(len(values))
    left = np.maximum(0, positions - int(window_size) + 1)
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=float)))
    return (cumulative[positions + 1] - cumulative[left]) / (positions - left + 1)


def required_alarm_samples(persistence_sec, step_sec):
    return max(1, int(math.ceil(persistence_sec / step_sec)))


def preictal_alarm_hits(alarm_sec, onset_sec, protocol):
    start = alarm_sec + protocol.sph_sec
    return start <= onset_sec < start + protocol.sop_sec


def generate_alarm_events(prob_smooth, threshold, end_times_sec, step_sec, protocol, *, required_samples=None):
    """Generate alarms for one continuous segment, at window availability times."""
    probabilities = np.asarray(prob_smooth, dtype=float).reshape(-1)
    times = np.asarray(end_times_sec, dtype=float).reshape(-1)
    if len(probabilities) != len(times) or step_sec <= 0:
        raise ValueError("Invalid alarm timestamps or sampling step")
    if not np.all(np.isfinite(probabilities)) or not np.all(np.isfinite(times)):
        raise ValueError("Alarm inputs must be finite")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Alarm threshold must lie in [0, 1]")
    if len(times) > 1 and not np.allclose(np.diff(times), step_sec, rtol=0, atol=1e-7):
        raise ValueError("Each alarm sequence must be a single continuous segment")
    if required_samples is None:
        required_samples = required_alarm_samples(protocol.persistence_sec, step_sec)
    elif int(required_samples) != required_samples or required_samples < 1:
        raise ValueError("Required alarm windows must be a positive integer")
    refractory_until = -np.inf
    alarms = []
    edges = np.flatnonzero(np.diff(probabilities > threshold, prepend=False, append=False))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start < required_samples:
            continue
        if times[start] < refractory_until:
            start += np.searchsorted(times[start:stop], refractory_until, side="left")
        position = int(start + required_samples - 1)
        if position < stop:
            time_sec = float(times[position])
            alarms.append({
                "segment_position": position,
                "time_sec": time_sec,
                "probability": float(probabilities[position]),
            })
            refractory_until = time_sec + protocol.refractory_sec
    return alarms


def validate_timeline(timeline, interictal_count, preictal_count):
    if timeline.get("timeline_version") != 1 or timeline.get("verified") is not True:
        raise ValueError("A verified version-1 source timeline is required")
    if timeline.get("step_sec", 0) <= 0:
        raise ValueError("Timeline step must be positive")
    seen = []
    for segment in timeline["segments"]:
        indices = segment["sample_indices"]
        starts = np.asarray(segment["window_start_sec"], dtype=float)
        ends = np.asarray(segment["window_end_sec"], dtype=float)
        if not len(indices) or len(indices) != len(starts) or len(starts) != len(ends):
            raise ValueError("Timeline segment lengths do not match")
        if not np.all(np.isfinite(starts)) or not np.all(np.isfinite(ends)) or np.any(ends <= starts):
            raise ValueError("Invalid input-window intervals")
        if len(starts) > 1 and not np.allclose(np.diff(starts), timeline["step_sec"], rtol=0, atol=1e-7):
            raise ValueError("A timeline segment crosses a missing window or time gap")
        phase = segment["phase"]
        if phase == "interictal":
            if any(index < 0 or index >= interictal_count for index in indices):
                raise ValueError("Interictal timeline does not preserve original row membership")
        elif phase == "preictal":
            if any(index < interictal_count or index >= interictal_count + preictal_count for index in indices):
                raise ValueError("Preictal timeline does not preserve original row membership")
            onset = segment.get("seizure_onset_sec")
            if onset is None or not math.isfinite(onset) or np.any(ends > onset + 1e-7):
                raise ValueError("Preictal windows must end no later than the annotated onset")
        else:
            raise ValueError("Only interictal and preictal windows belong to prediction evaluation")
        seen.extend(indices)
    if sorted(seen) != list(range(interictal_count + preictal_count)):
        raise ValueError("Timeline duplicates or omits original test rows")


def load_timeline(path, interictal_count=None, preictal_count=None, *, verify_phases=None):
    timeline = json.loads(Path(path).read_text(encoding="utf-8"))
    timeline["array_files"] = {k: resolve_identity(v) for k, v in timeline["array_files"].items()}
    annotation = timeline["verification"]["preictal_annotation"]
    annotation["annotation_source"] = resolve_identity(annotation["annotation_source"])
    if timeline.get("preictal_annotation_verified") is not True:
        raise ValueError("A raw-waveform-checked seizure onset annotation is required; recover annotated timelines first")
    for phase, identity in timeline["array_files"].items():
        if verify_phases is not None and phase not in verify_phases:
            continue
        if file_identity(identity["path"]) != identity:
            raise ValueError("{} data changed after time recovery; regenerate the timeline".format(phase))
    annotation_source = timeline["verification"]["preictal_annotation"]["annotation_source"]
    if annotation_source_identity(annotation_source["path"]) != annotation_source:
        raise ValueError("Source seizure annotations changed; regenerate the timeline")
    if interictal_count is None:
        interictal_count = timeline["interictal_count"]
    if preictal_count is None:
        preictal_count = timeline["preictal_count"]
    validate_timeline(timeline, interictal_count, preictal_count)
    return timeline


def interval_union_duration(intervals):
    if not intervals:
        return 0.0
    duration = 0.0
    left, right = sorted(intervals)[0]
    for start, end in sorted(intervals)[1:]:
        if start <= right:
            right = max(right, end)
        else:
            duration += right - left
            left, right = start, end
    return float(duration + right - left)


def interictal_duration_sec(timeline):
    intervals_by_record = {}
    for segment in timeline["segments"]:
        if segment["phase"] == "interictal":
            intervals_by_record.setdefault(segment["record_id"], []).extend(
                zip(segment["window_start_sec"], segment["window_end_sec"])
            )
    return sum(interval_union_duration(intervals) for intervals in intervals_by_record.values())


def prepare_segments(probability, timeline, window_size):
    probability = np.asarray(probability, dtype=float).reshape(-1)
    if len(probability) != timeline["interictal_count"] + timeline["preictal_count"]:
        raise ValueError("Probability count differs from source timeline")
    if not np.all(np.isfinite(probability)) or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be finite and lie in [0, 1]")
    return [
        (segment, causal_mean(probability[segment["sample_indices"]], window_size))
        for segment in timeline["segments"]
    ]


def evaluate_prepared_segments(prepared_segments, timeline, threshold, protocol):
    alarms = []
    detected = False
    for segment_id, (segment, smoothed) in enumerate(prepared_segments):
        events = generate_alarm_events(
            smoothed, threshold, segment["window_end_sec"], timeline["step_sec"], protocol
        )
        for event in events:
            position = event.pop("segment_position")
            event.update({
                "segment_id": segment_id,
                "source_record": segment["record_id"],
                "phase": segment["phase"],
                "sample_index": int(segment["sample_indices"][position]),
                "input_window_start_sec": float(segment["window_start_sec"][position]),
                "input_window_end_sec": float(segment["window_end_sec"][position]),
                "window_start_sec": event["time_sec"] + protocol.sph_sec,
                "window_end_sec": event["time_sec"] + protocol.sph_sec + protocol.sop_sec,
                "seizure_onset_sec": segment.get("seizure_onset_sec"),
                "lead_time_sec": None,
            })
            if segment["phase"] == "interictal":
                event["classification"] = "false_interictal"
            else:
                onset = float(segment["seizure_onset_sec"])
                lead = onset - event["time_sec"]
                event["lead_time_sec"] = lead
                if preictal_alarm_hits(event["time_sec"], onset, protocol):
                    event["classification"] = "duplicate_preictal" if detected else "true_preictal"
                    detected = True
                elif lead < protocol.sph_sec:
                    event["classification"] = "late_preictal"
                else:
                    event["classification"] = "early_preictal"
            alarms.append(event)
    true_alarms = [event for event in alarms if event["classification"] == "true_preictal"]
    false_alarms = [event for event in alarms if event["classification"] == "false_interictal"]
    invalid_preictal = [event for event in alarms if event["phase"] == "preictal" and event not in true_alarms]
    duration_sec = interictal_duration_sec(timeline)
    duration_hour = duration_sec / 3600.0
    return {
        "alarms": alarms,
        "true_alarms": true_alarms,
        "false_alarms": false_alarms,
        "invalid_preictal_alarms": invalid_preictal,
        "true_alarm_count": len(true_alarms),
        "false_alarm_count": len(false_alarms),
        "missed_seizures": int(not detected),
        "seizure_sensitivity": int(detected),
        "interictal_duration_sec": duration_sec,
        "interictal_duration_hour": duration_hour,
        "fpr_h": len(false_alarms) / duration_hour if duration_hour else float("nan"),
        "prediction_lead_time_sec": true_alarms[0]["lead_time_sec"] if true_alarms else float("nan"),
        "interictal_segment_count": sum(segment["phase"] == "interictal" for segment, _ in prepared_segments),
        "preictal_segment_count": sum(segment["phase"] == "preictal" for segment, _ in prepared_segments),
    }


def evaluate_prediction(probability, timeline, threshold, protocol):
    return evaluate_prepared_segments(
        prepare_segments(probability, timeline, protocol.moving_average_length), timeline, threshold, protocol
    )


def select_validation_threshold(probability, timeline, protocol):
    """Calibrate on this checkpoint's held-out validation fold, never its test fold."""
    prepared = prepare_segments(probability, timeline, protocol.moving_average_length)
    best = None
    candidates = np.arange(protocol.th_min, protocol.th_max + 1e-12, protocol.th_step)
    for threshold in candidates:
        result = evaluate_prepared_segments(prepared, timeline, float(threshold), protocol)
        fpr = result["fpr_h"]
        if not math.isfinite(fpr):
            raise ValueError("Validation requires positive interictal monitoring duration")
        objective = result["seizure_sensitivity"] - 0.1 * fpr if fpr <= protocol.max_fpr_per_hour else -1.0 - fpr
        if best is None or objective > best[0]:
            best = (objective, float(threshold), result)
    return best[1], best[2]
