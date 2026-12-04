"""Prepare CHB positives in [onset-SPH-SOP, onset-SPH), preserving real EDF gaps.

Original interictal/ictal arrays are referenced read-only. New raw positives,
STFT, timelines and split manifests live separately from legacy experiments.
"""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import copy
import csv
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_dataset.array_paths import stft_array_path
from EEG_eval.data_configuration import data_folder_name, experiment_name
from EEG_eval.prediction_protocol import file_identity, json_digest, load_timeline, validate_timeline
from scripts.audit_prediction_inputs import read_dataset_configuration
from scripts.recover_prediction_timeline import annotation_candidates


def source_inventory(patient_root):
    import mne
    result = []
    for group in ("seizure", "seizure-supplement", "unseizure"):
        for path in sorted((patient_root / group).glob("*.edf")):
            with mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR") as raw:
                start = raw.info["meas_date"]
                if start is None:
                    raise ValueError("EDF recording start time is absent: {}".format(path))
                result.append({
                    "path": str(path.resolve()), "group": group,
                    "start_epoch": start.timestamp(),
                    "duration_sec": raw.n_times / float(raw.info["sfreq"]),
                    "identity": file_identity(path),
                })
    return result


def plan_windows(onset_epoch, sph_sec, sop_sec, records, target_path, ictal_intervals=(),
                 window_sec=5, step_sec=5):
    """Use a single target-anchored grid; each whole clip must fit one EDF."""
    left, right = onset_epoch - sph_sec - sop_sec, onset_epoch - sph_sec
    count = max(0, int(np.floor((sop_sec - window_sec) / step_sec)) + 1)
    candidates = sorted(
        (record for record in records if record["group"] != "unseizure"),
        key=lambda record: (record["path"] != target_path, record["group"] != "seizure-supplement", record["path"]),
    )
    negatives = [(record["start_epoch"], record["start_epoch"] + record["duration_sec"])
                 for record in records if record["group"] == "unseizure"]
    windows = []
    rejected_ictal, rejected_negative = 0, 0
    for index in range(count):
        start = left + index * step_sec
        end = start + window_sec
        source = next((record for record in candidates
                       if record["start_epoch"] <= start + 1e-6
                       and record["start_epoch"] + record["duration_sec"] >= end - 1e-6), None)
        if source is None:
            continue
        if any(start < b and end > a for a, b in ictal_intervals):
            rejected_ictal += 1
            continue
        if any(start < b and end > a for a, b in negatives):
            rejected_negative += 1
            continue
        windows.append({
            "grid_index": index, "source_file": source["path"], "source_identity": source["identity"],
            "source_start_sec": start - source["start_epoch"],
            "source_end_sec": end - source["start_epoch"],
            "window_start_sec": start - onset_epoch, "window_end_sec": end - onset_epoch,
        })
    return {
        "windows": windows, "expected_window_count": count,
        "available_window_count": len(windows), "available_duration_sec": len(windows) * window_sec,
        "missing_duration_sec": sop_sec - len(windows) * window_sec,
        "complete_interval": len(windows) == count,
        "rejected_ictal_windows": rejected_ictal, "rejected_interictal_overlap_windows": rejected_negative,
    }


def window_pieces(windows, step_sec):
    pieces = []
    for row, window in enumerate(windows):
        if (not pieces or pieces[-1][-1][1]["source_file"] != window["source_file"]
                or abs(pieces[-1][-1][1]["window_start_sec"] + step_sec - window["window_start_sec"]) > 1e-7):
            pieces.append([])
        pieces[-1].append((row, window))
    return pieces


def retain_cluster_first(selected, all_plans, onset_times):
    """Keep the chronologically first eligible event of each connected cluster."""
    parent = {(plan["patient_id"], plan["fold_id"]): (plan["patient_id"], plan["fold_id"]) for plan in all_plans}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for plan in all_plans:
        key = (plan["patient_id"], plan["fold_id"])
        for neighbor in plan.get("overlapping_folds", []):
            other = (plan["patient_id"], neighbor["fold_id"])
            if other in parent:
                parent[find(other)] = find(key)
    kept, dropped, earliest = [], [], {}
    for plan in sorted(selected, key=lambda item: (item["patient_id"], onset_times[(item["patient_id"], item["fold_id"])])):
        key = (plan["patient_id"], plan["fold_id"])
        component = find(key)
        if component not in earliest:
            earliest[component] = plan["fold_id"]
            kept.append(plan)
        else:
            dropped.append({"patient_id": plan["patient_id"], "fold_id": plan["fold_id"],
                            "retained_fold_id": earliest[component]})
    return sorted(kept, key=lambda plan: (plan["patient_id"], plan["fold_id"])), dropped


def actual_onset_times(plans):
    import mne
    starts, result = {}, {}
    for plan in plans:
        path = plan["target_source_file"]
        if path not in starts:
            with mne.io.read_raw_edf(path, preload=False, verbose="ERROR") as raw:
                starts[path] = raw.info["meas_date"].timestamp()
        result[(plan["patient_id"], plan["fold_id"])] = starts[path] + plan["annotated_onset_sec"]
    return result


def annotation_override_path(args, patient_id):
    experiment_root = args.experiment_root or ROOT / "experiments" / experiment_name(args.sph_second, args.sop_second)
    return Path(experiment_root) / "source_annotations" / "CHB" / ("patient{}.json".format(patient_id))


def complete_ictal_intervals(args, patient_id, legacy_intervals):
    """Use a verified complete-source snapshot, including unselected seizures."""
    path = annotation_override_path(args, patient_id)
    if not path.is_file():
        return legacy_intervals
    content = json.loads(path.read_text(encoding="utf-8"))
    if (content.get("version") != 1 or content.get("dataset") != "CHB"
            or content.get("patient_id") != patient_id or not content.get("verified")):
        raise ValueError("Invalid complete-source annotation snapshot: {}".format(path))
    for source in content["source_files"]:
        if file_identity(source["path"]) != source:
            raise ValueError("Complete-source annotation input changed: {}".format(source["path"]))
    intervals = [(event["onset_epoch"], event["end_epoch"]) for event in content["events"]]
    if any(not start < end for start, end in intervals):
        raise ValueError("Invalid full-source seizure interval")
    if any(not any(abs(start - a) < 1e-6 and abs(end - b) < 1e-6 for a, b in intervals)
           for start, end in legacy_intervals):
        raise ValueError("Complete annotations omit a known legacy seizure")
    return intervals


def plan_patient(args, patient_id, patient_name, fold_ids, data_root):
    patient_root = data_root / patient_name
    records = source_inventory(patient_root)
    seizure_records = sorted((record for record in records if record["group"] == "seizure"),
                             key=lambda record: record["path"])
    annotation_source, annotations = annotation_candidates(patient_id, len(seizure_records), "CHB")[0]
    ictal_intervals = [
        (record["start_epoch"] + start, record["start_epoch"] + end)
        for record, (start, end) in zip(seizure_records, annotations)
    ]
    ictal_intervals = complete_ictal_intervals(args, patient_id, ictal_intervals)
    plans = []
    for fold_id in fold_ids:
        timeline_path = Path(args.legacy_timeline_root) / "CHB" / ("patient{}".format(patient_id)) / ("fold{}.json".format(fold_id))
        original = load_timeline(timeline_path)
        annotation = original["verification"]["preictal_annotation"]
        target = seizure_records[fold_id]
        if (Path(annotation["source_file"]).resolve() != Path(target["path"]).resolve()
                or annotation["annotated_onset_sec_in_source"] != annotations[fold_id][0]):
            raise ValueError("Legacy annotation, source EDF and configured fold disagree")
        onset = target["start_epoch"] + annotations[fold_id][0]
        plan = plan_windows(onset, args.sph_second, args.sop_second, records, target["path"],
                            ictal_intervals, args.window_length, args.step)
        plan.update({
            "patient_id": patient_id, "patient_name": patient_name, "fold_id": fold_id,
            "target_source_file": target["path"], "annotated_onset_sec": annotations[fold_id][0],
            "annotation_source": file_identity(annotation_source),
            "legacy_timeline_path": str(timeline_path.resolve()),
            "sph_sec": args.sph_second, "sop_sec": args.sop_second,
            "step_sec": args.step, "window_sec": args.window_length,
            "sample_rate_hz": args.sfreq, "channels": args.channels,
            "preictal_channel_order": "chb_pick_list",
        })
        plans.append(plan)
    # Shared positive signal in different seizure folds would leak across splits.
    for first_index, first in enumerate(plans):
        for second in plans[first_index + 1:]:
            common = [
                (a["window_start_sec"] + seizure_records[first["fold_id"]]["start_epoch"]
                 + first["annotated_onset_sec"], a["window_end_sec"] + seizure_records[first["fold_id"]]["start_epoch"]
                 + first["annotated_onset_sec"]) for a in first["windows"]
            ]
            other_onset = seizure_records[second["fold_id"]]["start_epoch"] + second["annotated_onset_sec"]
            overlap = sum(max(0.0, min(b, window["window_end_sec"] + other_onset)
                                     - max(a, window["window_start_sec"] + other_onset))
                          for a, b in common for window in second["windows"])
            if overlap:
                first.setdefault("overlapping_folds", []).append({"fold_id": second["fold_id"], "overlap_sec": overlap})
                second.setdefault("overlapping_folds", []).append({"fold_id": first["fold_id"], "overlap_sec": overlap})
    return plans


class FilteredRecords:
    """Keep at most one full filtered EDF in memory."""
    def __init__(self, patient_id, channels):
        self.patient_id, self.channels = patient_id, channels
        self.path, self.data = None, None
        self.channel_names = ()

    def get(self, path):
        if path != self.path:
            import mne
            from EEG_preprocess.chb_edf_file import CHBEdfFile
            self.data = None
            with mne.use_log_level("ERROR"):
                reader = CHBEdfFile(path, self.patient_id, self.channels, doing_lowpass_filter=True)
                try:
                    self.channel_names = tuple(reader.get_pick_channels())
                    self.data = reader.get_preprocessed_data()
                    if tuple(reader.get_channel_names()) != self.channel_names:
                        raise ValueError("EDF output does not follow the configured CHB channel order")
                finally:
                    reader._raw_data.close()
            self.path = path
        return self.data


def checked_write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise FileExistsError("Existing prepared data differ; use a new experiment directory: {}".format(path))
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def replace_json(path, value):
    """Publish generated metadata atomically after its inputs are verified."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent),
                                     prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = stream.name
    try:
        os.replace(temporary, str(path))
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def preparation_lock(experiment_root):
    """Prevent two writers from updating the same experiment at once."""
    with (experiment_root / ".prepare.lock").open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another CHB preparation is using this experiment") from error
        yield


def begin_ready_amendment(args, experiment_root, data_root, patient_names):
    """Freeze an untrained ready experiment and preserve its previous metadata."""
    path = experiment_root / "folds.json"
    if not path.is_file() or not args.revision_note or args.patient_ids or args.audit_only or args.prepare_complete_only:
        raise ValueError("Ready amendments require a complete-cohort run and a revision_note")
    if any((experiment_root / "model").rglob("*.pth")):
        raise ValueError("An experiment with trained weights cannot be amended; use a new experiment directory")
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("status") == "preparing_revision":
        backup = Path(previous["amendment_backup"])
        original = json.loads((backup / "folds.json").read_text(encoding="utf-8"))
    elif previous.get("status") == "ready":
        original = previous
        backup = experiment_root / "amendments" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup.mkdir(parents=True)
        for name in ("folds.json", "data_preparation_audit.json", "excluded_preictal_folds.csv", "nested_training_plan.json"):
            if (experiment_root / name).is_file():
                shutil.copy2(experiment_root / name, backup / name)
        for pid, name in patient_names.items():
            references = data_root / name / data_folder_name(int(args.sop_second / 60), args.step, args.channels, args.sph_second) / "array_references.json"
            if references.is_file():
                shutil.copy2(references, backup / ("patient{}_array_references.json".format(pid)))
    else:
        raise ValueError("Only a ready experiment or its interrupted amendment may be amended")
    pending = copy.deepcopy(original)
    pending.update(status="preparing_revision", amendment_backup=str(backup.resolve()), revision_note=args.revision_note)
    replace_json(path, pending)
    return {"amended_at": datetime.now().astimezone().isoformat(), "note": args.revision_note,
            "previous_manifest_sha256": json_digest(original), "backup_directory": str(backup.resolve())}


def verify_positive_pieces(raw_array, pieces, fs, channel_names_by_source=None):
    import mne
    from scipy.signal import butter, sosfiltfilt
    checks = []
    sos = butter(4, [4, 40], btype="bandpass", fs=fs, output="sos")
    for piece in pieces:
        rows = sorted({0, len(piece) // 2, len(piece) - 1})
        source = piece[0][1]["source_file"]
        picks = (list(channel_names_by_source[source]) if channel_names_by_source is not None
                 else ["FP1-F7", "F7-T7", "T7-P7", "P7-O1"])
        with mne.io.read_raw_edf(source, preload=False, verbose="ERROR") as raw:
            for local in rows:
                row, window = piece[local]
                first = sosfiltfilt(sos, np.asarray(raw_array[row, :, :len(picks)], dtype=float).T,
                                    axis=1)[:, 64:-64]
                original_fs = float(raw.info["sfreq"])
                reference = raw.get_data(picks=picks, start=round(window["source_start_sec"] * original_fs),
                                         stop=round(window["source_end_sec"] * original_fs))
                if original_fs != fs:
                    from scipy.signal import resample_poly
                    reference = resample_poly(reference, int(fs), int(original_fs), axis=1)
                second = sosfiltfilt(sos, reference, axis=1)[:, 64:-64]
                first -= first.mean(axis=1, keepdims=True)
                second -= second.mean(axis=1, keepdims=True)
                norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
                informative = norms > 1e-24
                correlations = np.sum(first[informative] * second[informative], axis=1) / norms[informative]
                if not len(correlations) or not np.all(np.isfinite(correlations)) or np.any(correlations < 0.9):
                    raise ValueError("New preictal row {} failed the EDF channel-order check for {}".format(
                        row, window["source_file"]))
                checks.append({"saved_row": row, "source_file": window["source_file"],
                               "source_start_sec": window["source_start_sec"],
                               "correlation": float(np.median(correlations)),
                               "minimum_channel_correlation": float(np.min(correlations)),
                               "channel_names": picks})
    return checks


def prepare_fold(args, plan, data_root, experiment_root, filtered):
    pid, fold = plan["patient_id"], plan["fold_id"]
    base = data_root / plan["patient_name"] / data_folder_name(
        int(args.sop_second / 60), args.step, args.channels, args.sph_second)
    base.mkdir(parents=True, exist_ok=True)
    old = load_timeline(plan["legacy_timeline_path"])
    old_base = Path(old["array_files"]["preictal"]["path"]).parent
    recipe = json_digest(plan)
    raw_path, stft_path = base / ("preictal{}.npy".format(fold)), base / ("preictal_stft{}.npy".format(fold))
    receipt_path = base / ("prepared_fold{}.json".format(fold))
    timeline_path = experiment_root / "timelines" / "CHB" / ("patient{}".format(pid)) / ("fold{}.json".format(fold))
    overwrite = getattr(args, "overwrite_channel_order", False)
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        matches_recipe = receipt["recipe_sha256"] == recipe
        matches_files = matches_recipe and all(
            Path(item["path"]).is_file() and file_identity(item["path"]) == item
            for item in receipt["generated_files"]
        )
        if matches_files:
            load_timeline(timeline_path)
            return "cached"
        if not overwrite and not matches_recipe:
            raise ValueError("Prepared fold recipe changed: {}".format(receipt_path))
        if not overwrite:
            raise ValueError("Prepared fold files changed")
    if not overwrite and (raw_path.exists() or stft_path.exists() or timeline_path.exists()):
        raise FileExistsError("Incomplete output already exists; use a new data/experiment directory: {}".format(base))
    raw_array = np.empty((len(plan["windows"]), int(args.window_length * args.sfreq), args.channels), dtype=np.float32)
    channel_names_by_source = {}
    for source_path in dict.fromkeys(window["source_file"] for window in plan["windows"]):
        source = filtered.get(source_path)
        channel_names_by_source[source_path] = filtered.channel_names
        for row, window in enumerate(plan["windows"]):
            if window["source_file"] != source_path:
                continue
            clip = source[round(window["source_start_sec"] * args.sfreq):round(window["source_end_sec"] * args.sfreq)]
            if clip.shape != raw_array[row].shape:
                raise ValueError("Source clip shape does not match the configured EEG input")
            raw_array[row] = clip
    pieces = window_pieces(plan["windows"], args.step)
    waveform_checks = verify_positive_pieces(raw_array, pieces, args.sfreq, channel_names_by_source)
    from EEG_preprocess.offline_stft_precompute import compute_stft_batch_chb_style
    stft = compute_stft_batch_chb_style(raw_array.transpose(0, 2, 1), fs=args.sfreq)
    if not np.all(np.isfinite(raw_array)) or not np.all(np.isfinite(stft)):
        raise ValueError("Prepared raw/STFT array contains nonfinite values")
    with tempfile.TemporaryDirectory(dir=str(base)) as temporary:
        staged_raw = Path(temporary) / raw_path.name
        staged_stft = Path(temporary) / stft_path.name
        np.save(staged_raw, raw_array, allow_pickle=False)
        np.save(staged_stft, stft, allow_pickle=False)
        os.replace(staged_raw, raw_path)
        os.replace(staged_stft, stft_path)
    segments = [copy.deepcopy(segment) for segment in old["segments"] if segment["phase"] == "interictal"]
    n_inter = old["interictal_count"]
    for index, piece in enumerate(pieces):
        segments.append({
            "phase": "preictal", "record_id": "preictal_fold{}_part{}".format(fold, index),
            "clock": "seconds_relative_to_annotated_target_seizure_onset",
            "seizure_onset_sec": 0.0, "source_file": piece[0][1]["source_file"],
            "sample_indices": [n_inter + row for row, window in piece],
            "window_start_sec": [window["window_start_sec"] for row, window in piece],
            "window_end_sec": [window["window_end_sec"] for row, window in piece],
        })
    timeline = {
        "timeline_version": 1, "verified": True, "dataset": "CHB",
        "preictal_annotation_verified": True, "patient_id": pid, "outer_fold_id": fold,
        "sample_rate_hz": args.sfreq, "step_sec": args.step, "clip_duration_sec": args.window_length,
        "interictal_count": n_inter, "preictal_count": len(raw_array),
        "preictal_definition": {"sph_sec": args.sph_second, "sop_sec": args.sop_second,
                                "label_interval": "[onset-SPH-SOP, onset-SPH)"},
        "array_files": {"interictal": old["array_files"]["interictal"], "preictal": file_identity(raw_path)},
        "verification": {
            "interictal_source_timeline": file_identity(plan["legacy_timeline_path"]),
            "preictal_annotation": {
                "annotation_source": plan["annotation_source"],
                "source_file": plan["target_source_file"],
                "annotated_onset_sec_in_source": plan["annotated_onset_sec"],
                "raw_waveform_checks": waveform_checks,
                "recipe_sha256": recipe,
            },
        },
        "membership_policy": "original interictal fold membership; newly cut SPH/SOP positives; source gaps preserved",
        "segments": segments,
    }
    validate_timeline(timeline, n_inter, len(raw_array))
    write_json = replace_json if overwrite else checked_write_json
    write_json(timeline_path, timeline)
    write_json(receipt_path, {
        "recipe_sha256": recipe, "generated_files": [file_identity(raw_path), file_identity(stft_path), file_identity(timeline_path)],
        "positive_window_count": len(raw_array), "positive_duration_sec": len(raw_array) * args.window_length,
    })
    return "overwritten" if overwrite else "prepared"


def write_references(args, plans, data_root):
    for pid in sorted({plan["patient_id"] for plan in plans}):
        patient_plans = [plan for plan in plans if plan["patient_id"] == pid]
        first = patient_plans[0]
        base = data_root / first["patient_name"] / data_folder_name(int(args.sop_second / 60), args.step, args.channels, args.sph_second)
        files = {}
        for plan in patient_plans:
            fold = plan["fold_id"]
            old = load_timeline(plan["legacy_timeline_path"])
            old_base = Path(old["array_files"]["preictal"]["path"]).parent
            for phase in ("interictal", "ictal"):
                path = old_base / ("{}{}.npy".format(phase, fold))
                files["{}{}".format(phase, fold)] = file_identity(path)
                files["{}_stft{}".format(phase, fold)] = file_identity(stft_array_path(old_base, phase, fold))
        value = {
            "version": 1, "dataset": "CHB", "sph_sec": args.sph_second, "sop_sec": args.sop_second,
            "policy": "read-only references; original arrays are not rewritten", "files": files,
        }
        path = base / "array_references.json"
        if path.is_file() and getattr(args, "amend_ready", False):
            old = json.loads(path.read_text(encoding="utf-8"))
            if any(value.get(key) != item for key, item in old.items() if key != "files"):
                raise ValueError("An amendment cannot change the data reference protocol")
            if any(files.get(key) != item for key, item in old["files"].items()):
                raise ValueError("An amendment may add original partitions but cannot replace existing arrays")
            if old != value:
                replace_json(path, value)
        else:
            checked_write_json(path, value)


def overwrite_prepared_folds(args, data_root, experiment_root):
    """Repair the channel order of selected active folds without redefining the split."""
    manifest_path = experiment_root / "folds.json"
    audit_path = experiment_root / "data_preparation_audit.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection = sorted(set(args.patient_ids))
    operation = {"patient_ids": selection, "data_root": str(data_root.resolve())}
    if manifest["status"] == "preparing_channel_order":
        if manifest.get("pending_channel_order_reprocessing") != operation:
            raise ValueError("Resume the interrupted overwrite with the same data root and patient IDs")
    elif manifest["status"] != "ready":
        raise ValueError("Channel-order overwrite requires an existing ready CHB experiment")
    if (manifest["dataset"], manifest["sph_sec"], manifest["sop_sec"]) != (
        "CHB", args.sph_second, args.sop_second
    ):
        raise ValueError("Overwrite settings differ from the existing CHB experiment")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    by_fold = {(plan["patient_id"], plan["fold_id"]): plan for plan in audit["plans"]}
    selected = []
    checked_sources = set()
    for pid in selection:
        fold_ids = manifest["patient_folds"].get(str(pid))
        if not fold_ids:
            raise ValueError(f"Patient {pid} has no active folds in the existing experiment")
        for fold in fold_ids:
            plan = by_fold[(pid, fold)]
            if not plan["complete_interval"] or (
                plan["channels"], plan["sample_rate_hz"], plan["step_sec"], plan["window_sec"]
            ) != (args.channels, args.sfreq, args.step, args.window_length):
                raise ValueError(f"Overwrite settings differ from the existing plan for patient {pid}, fold {fold}")
            base = data_root / plan["patient_name"] / data_folder_name(
                int(args.sop_second / 60), args.step, args.channels, args.sph_second
            )
            timeline_path = experiment_root / "timelines" / "CHB" / f"patient{pid}" / f"fold{fold}.json"
            timeline = json.loads(timeline_path.read_text(encoding="utf-8"))
            raw_path = base / f"preictal{fold}.npy"
            if (Path(timeline["array_files"]["preictal"]["path"]).resolve() != raw_path.resolve()
                    or not raw_path.is_file() or not (base / f"preictal_stft{fold}.npy").is_file()
                    or not (base / f"prepared_fold{fold}.json").is_file()):
                raise ValueError(f"Original output files are missing or point elsewhere for patient {pid}, fold {fold}")
            legacy = load_timeline(plan["legacy_timeline_path"])
            if timeline["array_files"]["interictal"] != legacy["array_files"]["interictal"]:
                raise ValueError(f"Interictal membership changed for patient {pid}, fold {fold}")
            original_windows = [
                (segment["source_file"], left, right)
                for segment in timeline["segments"] if segment["phase"] == "preictal"
                for left, right in zip(segment["window_start_sec"], segment["window_end_sec"])
            ]
            planned_windows = [
                (w["source_file"], w["window_start_sec"], w["window_end_sec"]) for w in plan["windows"]
            ]
            if original_windows != planned_windows:
                raise ValueError(f"Verified preictal windows differ from the source plan for patient {pid}, fold {fold}")
            for window in plan["windows"]:
                source = window["source_file"]
                if source not in checked_sources:
                    if file_identity(source) != window["source_identity"]:
                        raise ValueError(f"Source EDF changed since preparation: {source}")
                    checked_sources.add(source)
            plan["preictal_channel_order"] = "chb_pick_list"
            selected.append(plan)

    manifest["status"] = "preparing_channel_order"
    manifest["pending_channel_order_reprocessing"] = operation
    replace_json(manifest_path, manifest)
    prepare_selected(args, selected, data_root, experiment_root)
    replace_json(audit_path, audit)
    manifest["status"] = "ready"
    del manifest["pending_channel_order_reprocessing"]
    replace_json(manifest_path, manifest)
    print(f"Channel order verified for {len(selected)} folds across {len(selection)} patients", flush=True)
    return 0


def prepare_selected(args, plans, data_root, experiment_root):
    current_pid = None
    for plan in plans:
        pid = plan["patient_id"]
        if pid != current_pid:
            filtered = FilteredRecords(pid, args.channels)
            current_pid = pid
        status = prepare_fold(args, plan, data_root, experiment_root, filtered)
        print("{} patient {} fold {}: {} windows".format(
            status, pid, plan["fold_id"], plan["available_window_count"]), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient_ids", nargs="+", type=int)
    parser.add_argument("--data_root", type=Path)
    parser.add_argument("--output_data_root", type=Path,
                        help="write new arrays and references here, reading EDFs from --data_root")
    parser.add_argument("--overwrite_channel_order", action="store_true",
                        help="replace existing preictal arrays and timelines in place for the selected patients")
    parser.add_argument("--experiment_root", type=Path)
    parser.add_argument("--legacy_timeline_root", type=Path, default=ROOT / "evaluation" / "timelines_annotated")
    parser.add_argument("--sph_second", type=float, default=300)
    parser.add_argument("--sop_second", type=float, default=900)
    parser.add_argument("--channels", type=int, default=18)
    parser.add_argument("--sfreq", type=int, default=256)
    parser.add_argument("--window_length", type=int, default=5)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--short_record_policy", choices=("error", "available", "complete"), default="error")
    parser.add_argument("--cluster_policy", choices=("error", "first"), default="error",
                        help="first: retain the earliest seizure of each overlapping-positive cluster")
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--amend_ready", action="store_true",
                        help="explicitly revise an untrained ready experiment, preserving a metadata backup")
    parser.add_argument("--revision_note", help="reason for a ready-experiment amendment")
    parser.add_argument("--prepare_complete_only", action="store_true",
                        help="prepare unambiguous complete folds while short-record decisions are pending")
    args = parser.parse_args(argv)
    if args.sph_second < 0 or args.sop_second <= 0 or args.sop_second % 60 or args.step != args.window_length:
        parser.error("Use nonnegative SPH, whole-minute positive SOP and nonoverlapping input clips")
    if args.overwrite_channel_order and (not args.patient_ids or args.output_data_root is not None
                                         or args.amend_ready or args.audit_only or args.prepare_complete_only):
        parser.error("--overwrite_channel_order requires --patient_ids and the original data/experiment roots")
    names, folds, default_root = read_dataset_configuration("CHB")
    data_root = args.data_root or default_root
    output_data_root = args.output_data_root or data_root
    experiment_root = args.experiment_root or ROOT / "experiments" / experiment_name(args.sph_second, args.sop_second)
    experiment_root.mkdir(parents=True, exist_ok=True)
    args.experiment_root = experiment_root
    with preparation_lock(experiment_root):
        if args.overwrite_channel_order:
            return overwrite_prepared_folds(args, data_root, experiment_root)
        manifest_path = experiment_root / "folds.json"
        if (manifest_path.is_file()
                and json.loads(manifest_path.read_text(encoding="utf-8")).get("status") == "preparing_channel_order"):
            raise ValueError("Resume the pending CHB overwrite with --overwrite_channel_order")
        return prepare_experiment(args, names, folds, data_root, output_data_root, experiment_root)


def prepare_experiment(args, names, folds, data_root, output_data_root, experiment_root):
    revision = begin_ready_amendment(args, experiment_root, output_data_root, names) if args.amend_ready else None
    patient_ids = args.patient_ids or [int(pid) for pid in names]
    plans = []
    for pid in patient_ids:
        patient = plan_patient(args, pid, names[str(pid)], folds[str(pid)], data_root)
        plans.extend(patient)
        print("patient {}: {} complete, {} partial, {} empty".format(
            pid, sum(p["complete_interval"] for p in patient),
            sum(0 < p["available_window_count"] < p["expected_window_count"] for p in patient),
            sum(not p["available_window_count"] for p in patient)), flush=True)
    audit = {
        "dataset": "CHB", "sph_sec": args.sph_second, "sop_sec": args.sop_second,
        "expected_fold_count": len(plans), "complete_fold_count": sum(p["complete_interval"] for p in plans),
        "partial_fold_count": sum(0 < p["available_window_count"] < p["expected_window_count"] for p in plans),
        "empty_fold_count": sum(not p["available_window_count"] for p in plans),
        "plans": plans,
    }
    (experiment_root / "data_preparation_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("Audit: {} complete, {} partial, {} empty".format(
        audit["complete_fold_count"], audit["partial_fold_count"], audit["empty_fold_count"]), flush=True)
    if args.audit_only:
        return 0
    overlapping = any(plan.get("overlapping_folds") for plan in plans)
    if overlapping and args.cluster_policy == "error" and not args.prepare_complete_only:
        raise ValueError("Overlapping positive EEG requires a seizure-cluster policy; inspect data_preparation_audit.json")
    short = [plan for plan in plans if not plan["complete_interval"]]
    if short and args.short_record_policy == "error" and not args.prepare_complete_only:
        raise ValueError("Short-record policy requires confirmation; review data_preparation_audit.json")
    candidates = [plan for plan in plans if plan["available_window_count"]]
    dropped_cluster_folds = []
    if args.cluster_policy == "first":
        candidates, dropped_cluster_folds = retain_cluster_first(candidates, plans, actual_onset_times(candidates))
    selected = [plan for plan in candidates
                if plan["complete_interval"] or args.short_record_policy == "available"]
    if args.prepare_complete_only:
        selected = [plan for plan in plans if plan["complete_interval"]]
    write_references(args, plans, output_data_root)
    prepare_selected(args, selected, output_data_root, experiment_root)
    patient_folds = {str(pid): [plan["fold_id"] for plan in selected if plan["patient_id"] == pid] for pid in patient_ids}
    unavailable = {pid: {"usable_folds": ids, "reason": "fewer than three usable seizures for nested train/validation/test"}
                   for pid, ids in patient_folds.items() if len(ids) < 3}
    manifest = {
        "dataset": "CHB", "sph_sec": args.sph_second, "sop_sec": args.sop_second,
        "status": "pending_data_policy" if args.prepare_complete_only else "ready",
        "short_record_policy": args.short_record_policy,
        "cluster_policy": args.cluster_policy, "cluster_excluded_folds": dropped_cluster_folds,
        "source_patient_ids": patient_ids, "source_fold_ids": {str(pid): folds[str(pid)] for pid in patient_ids},
        "patient_folds": {pid: ids for pid, ids in patient_folds.items() if len(ids) >= 3},
        "unavailable_patients": unavailable,
        "excluded_folds": [{"patient_id": plan["patient_id"], "fold_id": plan["fold_id"],
                            "available_duration_sec": plan["available_duration_sec"],
                            "reason": ("later seizure in overlapping-positive cluster; " if any(
                                item["patient_id"] == plan["patient_id"] and item["fold_id"] == plan["fold_id"]
                                for item in dropped_cluster_folds) else "")
                            + ("no available window" if not plan["available_window_count"] else "incomplete SOP interval")}
                           for plan in plans if plan not in selected],
    }
    annotation_overrides = [file_identity(annotation_override_path(args, pid)) for pid in patient_ids
                            if annotation_override_path(args, pid).is_file()]
    if annotation_overrides:
        manifest["source_annotation_overrides"] = annotation_overrides
    manifest_path = experiment_root / "folds.json"
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if revision:
            manifest["preparation_revision"] = revision
        elif previous.get("preparation_revision"):
            manifest["preparation_revision"] = previous["preparation_revision"]
        if previous.get("status") == "ready" and previous != manifest and not args.amend_ready:
            raise FileExistsError("A ready split manifest is preserved; use a new experiment_root")
    replace_json(manifest_path, manifest)
    excluded_rows = [
        {"patient_id": plan["patient_id"], "patient_name": plan["patient_name"],
         "fold_id_zero_based": plan["fold_id"], "seizure_number_one_based": plan["fold_id"] + 1,
         "available_duration_sec": plan["available_duration_sec"], "missing_duration_sec": plan["missing_duration_sec"],
         "available_window_count": plan["available_window_count"],
         "rejected_ictal_windows": plan["rejected_ictal_windows"],
         "rejected_interictal_overlap_windows": plan["rejected_interictal_overlap_windows"],
         "source_file": plan["target_source_file"]}
        for plan in plans if not plan["complete_interval"]
    ]
    if excluded_rows:
        with (experiment_root / "excluded_preictal_folds.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(excluded_rows[0]))
            writer.writeheader()
            writer.writerows(excluded_rows)
    print("Fold manifest: {} | {} eligible patients, {} folds".format(
        manifest["status"], len(manifest["patient_folds"]),
        sum(len(ids) for ids in manifest["patient_folds"].values())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
