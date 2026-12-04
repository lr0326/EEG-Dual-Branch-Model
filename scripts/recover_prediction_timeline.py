"""Recover source timestamps without changing arrays or cross-validation membership.

An inverse shuffle is accepted only when signal continuity and independent raw
EDF waveform checks both support it. Unknown order is an error, not a default.
"""

import argparse
import ast
import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_eval.prediction_protocol import annotation_source_identity, file_identity, validate_timeline
from scripts.audit_prediction_inputs import CHANNELS, read_dataset_configuration


def as_btc(array, channels):
    if array.ndim != 3:
        raise ValueError("Source arrays must contain raw 3D EEG, got {}".format(array.shape))
    if array.shape[2] == channels:
        return array
    if array.shape[1] == channels:
        return array.transpose(0, 2, 1)
    raise ValueError("Unexpected source channel count: {}".format(array.shape))


def get_channel_names(patient_id, channel_count, dataset="HH"):
    source = ROOT / ("EEG_preprocess/chb_edf_file.py" if dataset == "CHB" else "EEG_preprocess/hh_edf_file.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    method = next(
        method for node in tree.body if isinstance(node, ast.ClassDef)
        for method in node.body if isinstance(method, ast.FunctionDef) and method.name == "get_pick_channels"
    )
    scope = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), scope)
    return scope["get_pick_channels"](SimpleNamespace(_patient_id=patient_id, ch_num=channel_count, get_n_channels=lambda: 23))


def annotation_candidates(patient_id, fold_count, dataset="HH"):
    """Select only annotation tables that describe this patient's current folds."""
    if dataset == "HH":
        from EEG_eval.hh_annotations import hh_annotation_candidates
        return hh_annotation_candidates(patient_id, fold_count)
    result = []
    seen = set()
    sources = ("EEG_preprocess/chb_preprocess.py",)
    for relative in sources:
        source = ROOT / relative
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or not any(
                isinstance(target, ast.Name) and target.id == "seizure_time_list" for target in node.targets
            ):
                continue
            try:
                annotations = ast.literal_eval(node.value).get(str(patient_id), [])
            except (ValueError, TypeError, AttributeError):
                continue
            key = tuple(tuple(pair) for pair in annotations)
            if len(annotations) == fold_count and key not in seen:
                seen.add(key)
                result.append((source, annotations))
    if not result:
        raise ValueError("No source annotation table matches all current patient folds")
    return result


def preictal_source_clock(window_count, onset_sec, clip_sec, step_sec, preictal_sec):
    """Keep the unrepresented tail between the last full clip and true onset."""
    start = max(0.0, float(onset_sec) - preictal_sec)
    expected = max(0, int(np.floor((float(onset_sec) - start - clip_sec) / step_sec)) + 1)
    if expected != window_count:
        raise ValueError("Annotated onset implies {} preictal rows, saved array has {}".format(expected, window_count))
    starts = start + np.arange(window_count) * step_sec
    ends = starts + clip_sec
    return starts, ends


def verify_preictal_annotations(patient_root, pre_arrays, patient_id, channels, fs, step_sec, clip_sec, preictal_sec, dataset="HH"):
    import mne
    from scipy.signal import butter, resample_poly, sosfiltfilt

    files = sorted((patient_root / "seizure").glob("*.edf"))
    if len(files) != len(pre_arrays):
        raise ValueError("Original seizure EDF count does not match the saved folds")
    candidates = annotation_candidates(patient_id, len(pre_arrays), dataset)
    channel_names = get_channel_names(patient_id, channels, dataset)[:4]
    sos = butter(4, [4, 40], btype="bandpass", fs=fs, output="sos")
    failures = []
    for source, annotations in candidates:
        verified = []
        try:
            for fold, (array, path, annotation) in enumerate(zip(pre_arrays, files, annotations)):
                onset = float(annotation[0])
                starts, ends = preictal_source_clock(len(array), onset, clip_sec, step_sec, preictal_sec)
                checks = []
                with mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR") as raw:
                    rows = sorted({min(len(array) - 1, 3), len(array) // 2, max(0, len(array) - 4)})
                    for row in rows:
                        saved = np.asarray(array[row, :, :4], dtype=float).T
                        original_fs = float(raw.info["sfreq"])
                        left = int(round(starts[row] * original_fs))
                        right = int(round(ends[row] * original_fs))
                        reference = raw.get_data(picks=channel_names, start=left, stop=right)
                        if original_fs != fs:
                            reference = resample_poly(reference, int(fs), int(original_fs), axis=1)
                        if reference.shape != saved.shape:
                            raise ValueError("Preictal annotation has an invalid raw-data interval")
                        first = sosfiltfilt(sos, saved, axis=1)[:, 64:-64]
                        second = sosfiltfilt(sos, reference, axis=1)[:, 64:-64]
                        correlation = float(np.median([
                            np.corrcoef(a, b)[0, 1] for a, b in zip(first, second)
                        ]))
                        if not np.isfinite(correlation) or correlation < 0.9:
                            raise ValueError("Fold {} preictal annotation failed waveform verification ({:.4f})".format(fold, correlation))
                        checks.append({"saved_row": row, "source_start_sec": float(starts[row]), "correlation": correlation})
                verified.append({
                    "source_file": str(path), "annotation_source": annotation_source_identity(source),
                    "annotated_onset_sec_in_source": onset,
                    "last_window_to_onset_gap_sec": onset - float(ends[-1]),
                    "source_window_start_sec": starts.tolist(), "source_window_end_sec": ends.tolist(),
                    "raw_waveform_checks": checks,
                })
            return verified
        except (ValueError, OSError) as error:
            failures.append("{}: {}".format(source, error))
    raise ValueError("No annotation table passed independent preictal waveform checks: {}".format(failures))


def raw_record_inventory(patient_root, step_sec, clip_sec, dataset="HH"):
    records = []
    for path in sorted((patient_root / "unseizure").glob("*.edf")):
        if dataset == "HH":
            from scripts.hh_source_clock import edf_header
            duration = edf_header(path)["duration_sec"]
            count = max(0, int(np.floor((duration - clip_sec) / step_sec)) + 1)
            records.append({"path": str(path), "record_id": path.name,
                            "duration_sec": duration, "window_count": count})
            continue
        import mne
        with mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR") as raw:
            duration = int(round((raw.n_times - 1) / raw.info["sfreq"]))
            count = max(0, int(np.floor((duration - clip_sec) / step_sec)) + 1)
            records.append({
                "path": str(path), "record_id": path.name,
                "duration_sec": duration, "window_count": count,
                "sample_rate_hz": float(raw.info["sfreq"]),
            })
    if not records:
        raise ValueError("No original interictal EDF records were found")
    return records


def array_features(arrays):
    starts = np.concatenate([array[:, 0, :8] for array in arrays]).astype(float)
    ends = np.concatenate([array[:, -1, :8] for array in arrays]).astype(float)
    within = np.concatenate([np.abs(array[:, 1, :8] - array[:, 0, :8]) for array in arrays])
    scale = float(np.median(within))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot verify continuity of constant or invalid EEG")
    return starts, ends, scale


def candidate_continuity(mapping, starts, ends, scale, record_boundaries, minimum_pairs=20):
    ordering = np.argsort(mapping)
    sorted_indices = mapping[ordering]
    valid = (np.diff(sorted_indices) == 1) & ~np.isin(sorted_indices[1:], record_boundaries)
    if np.sum(valid) < minimum_pairs:
        raise ValueError("Not enough adjacent source windows for chronology verification")
    differences = np.abs(starts[ordering][1:][valid] - ends[ordering][:-1][valid])
    return float(np.median(differences) / scale)


def raw_waveform_checks(arrays, mapping, records, patient_id, channels, fs, step_sec, dataset="HH", source_subset=False):
    """Compare recovered windows against independent raw-EDF waveforms."""
    from contextlib import nullcontext
    from scipy.signal import butter, resample_poly, sosfiltfilt

    sos = butter(4, [4, 40], btype="bandpass", fs=fs, output="sos")
    saved_offsets = np.cumsum([0] + [len(array) for array in arrays])
    source_offsets = np.cumsum([0] + [record["window_count"] for record in records])
    source_to_saved = {int(source): position for position, source in enumerate(mapping)}
    channel_names = get_channel_names(patient_id, channels, dataset)[:4]
    checks = []
    observed_records = set()
    for record_id, record in enumerate(records):
        count = record["window_count"]
        if source_subset:
            observed = np.sort(mapping[(mapping >= source_offsets[record_id])
                                       & (mapping < source_offsets[record_id + 1])] - source_offsets[record_id])
            if not len(observed):
                continue
            local_candidates = sorted({int(observed[0]), int(observed[len(observed) // 2]), int(observed[-1])})
        else:
            local_candidates = sorted({min(count - 1, 3), max(0, count // 2), max(0, count - 4)})
        observed_records.add(record["record_id"])
        if dataset == "HH":
            from scripts.hh_source_clock import edf_header, read_edf_channels
            header = edf_header(record["path"])
            reader = nullcontext(None)
        else:
            import mne
            reader = mne.io.read_raw_edf(record["path"], preload=False, verbose="ERROR")
        with reader as raw:
            # The original reader selected these channels before clipping.
            available = header["labels"] if dataset == "HH" else raw.ch_names
            picks = [name for name in channel_names if name in available]
            if len(picks) != len(channel_names):
                raise ValueError("Raw EDF lacks the channels needed to verify saved rows")
            for local_index in local_candidates:
                source_index = int(source_offsets[record_id] + local_index)
                if source_index not in source_to_saved:
                    continue
                saved_position = source_to_saved[source_index]
                fold = int(np.searchsorted(saved_offsets[1:], saved_position, side="right"))
                row = saved_position - saved_offsets[fold]
                saved = np.asarray(arrays[fold][row, :, :len(picks)], dtype=float).T
                if dataset == "HH":
                    left = local_index * step_sec
                    reference, original_fs = read_edf_channels(header, picks, left, left + saved.shape[1] / fs)
                else:
                    original_fs = float(raw.info["sfreq"])
                    start = int(round(local_index * step_sec * original_fs))
                    stop = start + int(round(saved.shape[1] / fs * original_fs))
                    reference = raw.get_data(picks=picks, start=start, stop=stop)
                if original_fs != fs:
                    reference = resample_poly(reference, int(fs), int(original_fs), axis=1)
                if reference.shape != saved.shape:
                    raise ValueError("Raw and saved windows have different durations")
                # A common passband removes harmless differences between old
                # preprocessing filters, while retaining the waveform identity.
                filtered_saved = sosfiltfilt(sos, saved, axis=1)[:, 64:-64]
                filtered_raw = sosfiltfilt(sos, reference, axis=1)[:, 64:-64]
                # Flat signal has no meaningful correlation. It can only be
                # checked for consistency with a flat source interval; its
                # precise location is supported by the independently verified
                # preprocessing permutation and informative windows elsewhere.
                flat_saved = float(np.max(np.std(filtered_saved, axis=1))) < 1e-12
                flat_raw = float(np.max(np.std(filtered_raw, axis=1))) < 1e-12
                if flat_saved or flat_raw:
                    if not (flat_saved and flat_raw):
                        raise ValueError("A flat saved window does not match its raw source")
                    checks.append({
                        "record_id": record["record_id"], "source_window": local_index,
                        "saved_fold_position": fold, "saved_row": int(row),
                        "median_channel_correlation": None,
                        "status": "flat_signal_consistent_not_time_distinguishing",
                    })
                    continue
                correlations = [
                    float(np.corrcoef(left, right)[0, 1])
                    for left, right in zip(filtered_saved, filtered_raw)
                ]
                checks.append({
                    "record_id": record["record_id"], "source_window": local_index,
                    "saved_fold_position": fold, "saved_row": int(row),
                    "median_channel_correlation": float(np.median(correlations)),
                })
    informative = [check for check in checks if check["median_channel_correlation"] is not None]
    correlations = np.asarray([check["median_channel_correlation"] for check in informative])
    informative_records = {check["record_id"] for check in informative}
    if (len(informative) < 3 or not np.all(np.isfinite(correlations))
            or informative_records != observed_records):
        raise ValueError("Insufficient independent raw waveform checks")
    if float(np.median(correlations)) < 0.9 or float(np.min(correlations)) < 0.75:
        raise ValueError("Recovered timestamps failed raw waveform verification: {}".format(
            [check for check in informative if check["median_channel_correlation"] < 0.9]
        ))
    return checks


def contiguous_segments(mapping, records, fold_start, fold_count, step_sec, clip_sec):
    source_offsets = np.cumsum([0] + [record["window_count"] for record in records])
    rows = []
    for row, source_index in enumerate(mapping[fold_start:fold_start + fold_count]):
        record_index = int(np.searchsorted(source_offsets[1:], source_index, side="right"))
        local_index = int(source_index - source_offsets[record_index])
        rows.append((record_index, local_index, row))
    rows.sort()
    segments = []
    previous = None
    for record_index, local_index, row in rows:
        if previous != (record_index, local_index - 1):
            segments.append({
                "phase": "interictal", "record_id": records[record_index]["record_id"],
                "source_file": records[record_index]["path"],
                "clock": "seconds_from_source_EDF_start", "sample_indices": [],
                "window_start_sec": [], "window_end_sec": [],
            })
        segment = segments[-1]
        segment["sample_indices"].append(row)
        segment["window_start_sec"].append(float(local_index * step_sec))
        segment["window_end_sec"].append(float(local_index * step_sec + clip_sec))
        previous = (record_index, local_index)
    return segments


def source_partition_ids(base, selected_folds):
    """Include excluded physical partitions when reconstructing the shuffle."""
    fold_ids = sorted(int(match.group(1)) for path in Path(base).glob("interictal*.npy")
                      if (match := re.fullmatch(r"interictal(\d+)\.npy", path.name)))
    if fold_ids != list(range(len(fold_ids))) or not set(selected_folds).issubset(fold_ids):
        raise ValueError("Source partitions are missing or not sequential from zero")
    return fold_ids


def recover_patient(args, patient_id, sequential_rng=None):
    dataset = getattr(args, "dataset", "HH")
    names, folds, configured_root = read_dataset_configuration(dataset)
    data_root = Path(args.data_root) if args.data_root else configured_root
    patient_root = data_root / names[str(patient_id)]
    channels = CHANNELS[patient_id] if dataset == "HH" else args.channels
    base = patient_root / "{}min_{}step_{}ch".format(args.preictal_min, args.step_sec, channels)
    selected_folds = list(folds[str(patient_id)])
    source_subset = getattr(args, "allow_source_subset", False)
    interictal_only = getattr(args, "interictal_only", False)
    # Inverting the preprocessing shuffle needs every original partition,
    # including partitions not selected by the current experiment.
    fold_ids = source_partition_ids(base, selected_folds)
    inter_paths = [base / "interictal{}.npy".format(fold) for fold in fold_ids]
    pre_paths = [base / "preictal{}.npy".format(fold) for fold in fold_ids]
    arrays = [as_btc(np.load(path, mmap_mode="r"), channels) for path in inter_paths]
    clips = {array.shape[1] / args.sample_rate for array in arrays}
    if len(clips) != 1:
        raise ValueError("Interictal windows have inconsistent lengths")
    clip_sec = clips.pop()
    if clip_sec != args.step_sec:
        raise ValueError("Legacy inverse-shuffle recovery currently requires nonoverlapping source clips")
    records = raw_record_inventory(patient_root, args.step_sec, clip_sec, dataset)
    original_count = sum(record["window_count"] for record in records)
    saved_count = sum(len(array) for array in arrays)
    if original_count < saved_count or (not source_subset and original_count - saved_count >= len(fold_ids)):
        raise ValueError("Raw EDF window count {} cannot explain {} saved rows".format(original_count, saved_count))
    starts, ends, scale = array_features(arrays)
    boundaries = np.cumsum([record["window_count"] for record in records])[:-1]
    candidates = [("already_ordered", np.arange(original_count)[:saved_count])]
    for seed in args.seeds:
        candidates.append(("per_patient_seed_{}".format(seed), np.random.RandomState(seed).permutation(original_count)[:saved_count]))
    if sequential_rng is not None:
        candidates.append(("cohort_sequential_seed_{}".format(args.seeds[0]), sequential_rng.permutation(original_count)[:saved_count]))
    unique = {}
    for label, mapping in candidates:
        unique.setdefault(mapping.tobytes(), (label, mapping))
    ranked = sorted(
        (candidate_continuity(mapping, starts, ends, scale, boundaries, minimum_pairs=5 if source_subset else 20), label, mapping)
        for label, mapping in unique.values()
    )
    best_ratio, method, mapping = ranked[0]
    if best_ratio > 3.0 or (len(ranked) > 1 and ranked[1][0] < best_ratio * 2.0):
        raise ValueError("No unambiguous inverse shuffle: {}".format(
            [(label, round(ratio, 3)) for ratio, label, _ in ranked]
        ))
    checks = raw_waveform_checks(arrays, mapping, records, patient_id, channels, args.sample_rate, args.step_sec,
                                 dataset, source_subset=source_subset)
    if interictal_only:
        source, annotations = annotation_candidates(patient_id, len(fold_ids), dataset)[0]
        seizure_files = sorted((patient_root / "seizure").glob("*.edf"))
        if len(seizure_files) != len(fold_ids):
            raise ValueError("Manual target annotations and current EDF files have different fold counts")
        pre_arrays = [None] * len(fold_ids)
        pre_annotations = [{
            "source_file": str(path.resolve()), "annotation_source": annotation_source_identity(source),
            "annotated_onset_sec_in_source": float(annotation[0]),
            "annotation_verification": "user-provided manual onset bound to the exact current EDF identity; positive rows are recut and waveform-checked under SPH/SOP",
            "source_identity": file_identity(path),
        } for path, annotation in zip(seizure_files, annotations)]
    else:
        pre_arrays = [as_btc(np.load(path, mmap_mode="r"), channels) for path in pre_paths]
        pre_annotations = verify_preictal_annotations(
            patient_root, pre_arrays, patient_id, channels, args.sample_rate,
            args.step_sec, clip_sec, args.preictal_min * 60, dataset,
        )
    verification = {
        "method": method,
        "source_window_count": original_count,
        "saved_window_count": saved_count,
        "dropped_legacy_tail_windows": 0 if source_subset else original_count - saved_count,
        "unrepresented_source_windows": original_count - saved_count,
        "source_subset": source_subset,
        "boundary_to_within_sample_difference_ratio": best_ratio,
        "candidate_ratios": {label: ratio for ratio, label, _ in ranked},
        "raw_waveform_checks": checks,
    }
    output = Path(args.output_root) / dataset / "patient{}".format(patient_id)
    output.mkdir(parents=True, exist_ok=True)
    saved_offset = 0
    paths = []
    for fold, inter_path, pre_path, inter_array, pre_array, annotation in zip(
        fold_ids, inter_paths, pre_paths, arrays, pre_arrays, pre_annotations
    ):
        if fold not in selected_folds:
            saved_offset += len(inter_array)
            continue
        if pre_array is not None and (pre_array.shape[1] / args.sample_rate != clip_sec or not len(pre_array)):
            raise ValueError("Invalid preictal input duration")
        pre_ratio = None
        if pre_array is not None:
            pre_starts, pre_ends, pre_scale = array_features([pre_array])
            pre_ratio = float(np.median(np.abs(pre_starts[1:] - pre_ends[:-1])) / pre_scale)
            if pre_ratio > 3.0:
                raise ValueError("Preictal fold {} is not verifiably continuous".format(fold))
        segments = contiguous_segments(mapping, records, saved_offset, len(inter_array), args.step_sec, clip_sec)
        n_pre = 0 if pre_array is None else len(pre_array)
        # The preprocessing loop clips backwards from the annotated seizure
        # onset. Keep that clock explicit instead of inventing a connection
        # between independent interictal EDFs and the preictal record.
        onset = annotation["annotated_onset_sec_in_source"]
        if n_pre:
            segments.append({
            "phase": "preictal", "record_id": "preictal_fold{}".format(fold),
            "clock": "seconds_relative_to_annotated_target_seizure_onset",
            "seizure_onset_sec": 0.0,
            "sample_indices": list(range(len(inter_array), len(inter_array) + n_pre)),
            "source_file": annotation["source_file"],
            "window_start_sec": [start - onset for start in annotation["source_window_start_sec"]],
            "window_end_sec": [end - onset for end in annotation["source_window_end_sec"]],
            })
        timeline = {
            "timeline_version": 1, "verified": True, "dataset": dataset,
            "preictal_annotation_verified": True,
            "patient_id": patient_id, "outer_fold_id": fold,
            "sample_rate_hz": args.sample_rate, "step_sec": args.step_sec,
            "clip_duration_sec": clip_sec,
            "interictal_count": len(inter_array), "preictal_count": n_pre,
            "array_files": {"interictal": file_identity(inter_path), **({"preictal": file_identity(pre_path)} if n_pre else {})},
            "verification": {
                **verification, "preictal_boundary_difference_ratio": pre_ratio,
                "preictal_annotation": annotation,
            },
            "membership_policy": "original NPY row membership unchanged; only evaluation timestamps recovered",
            "segments": segments,
        }
        validate_timeline(timeline, len(inter_array), n_pre)
        path = output / "fold{}.json".format(fold)
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if previous != timeline:
                raise FileExistsError("Existing timeline differs; use a new output directory: {}".format(path))
        else:
            with path.open("x", encoding="utf-8") as stream:
                json.dump(timeline, stream, ensure_ascii=False, indent=2, allow_nan=False)
        saved_offset += len(inter_array)
        paths.append(str(path))
    return {"patient_id": patient_id, "status": "verified", "source_partition_ids": fold_ids,
            "selected_fold_ids": selected_folds, "verification": verification, "timeline_files": paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("HH", "CHB"), default="HH")
    parser.add_argument("--channels", type=int, default=18, help="CHB channel count")
    parser.add_argument("--patient-ids", nargs="+", type=int, default=None)
    parser.add_argument("--data-root")
    parser.add_argument("--output-root", default=str(ROOT / "evaluation" / "timelines_annotated"))
    parser.add_argument("--preictal-min", type=int, default=15)
    parser.add_argument("--step-sec", type=int, default=5)
    parser.add_argument("--sample-rate", type=int, default=256)
    parser.add_argument("--seeds", nargs="+", type=int, default=[19980702, 20250830, 20221110])
    parser.add_argument("--allow-source-subset", action="store_true",
                        help="verify an explicitly retained prefix of the source permutation using observed raw EEG probes")
    parser.add_argument("--interictal-only", action="store_true",
                        help="recover negative rows and bind current manual onsets; recut positives separately under SPH/SOP")
    args = parser.parse_args()
    if args.patient_ids is None:
        args.patient_ids = ([1, 2, 3, 4, 5, 6] if args.dataset == "HH"
                            else [int(key) for key in read_dataset_configuration("CHB")[0]])
    results = []
    sequential_rng = np.random.RandomState(args.seeds[0])
    for patient_id in args.patient_ids:
        try:
            result = recover_patient(args, patient_id, sequential_rng)
            print("Patient {}: verified {} folds ({})".format(patient_id, len(result["timeline_files"]), result["verification"]["method"]), flush=True)
        except Exception as error:
            result = {"patient_id": patient_id, "status": "blocked", "error": "{}: {}".format(type(error).__name__, error)}
            print("Patient {}: {}".format(patient_id, result["error"]), flush=True)
        results.append(result)
    output = Path(args.output_root)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / ("CHB_recovery_report.json" if args.dataset == "CHB" else "recovery_report.json")
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(results, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return int(any(result["status"] != "verified" for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
