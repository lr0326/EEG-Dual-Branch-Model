"""Prepare HH positives in [seizure onset - 1200 s, seizure onset - 300 s).

Keep existing interictal membership and its verified chronology. Store newly
cut raw/STFT positives, preparation receipts and timelines separately. Cropped
HH interictal EDFs retain their original header clock; recover their true
source offsets from EEG before checking positive/negative overlap.
"""

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_dataset.array_paths import stft_array_path
from EEG_eval.data_configuration import data_folder_name, hh_experiment_root
from EEG_eval.prediction_protocol import annotation_source_identity, file_identity, json_digest, load_timeline, validate_timeline
from scripts.audit_prediction_inputs import CHANNELS, read_dataset_configuration
from scripts.hh_source_clock import edf_header, read_edf_channels, recover_negative_clocks
from scripts.prepare_chb_prediction_data import checked_write_json, replace_json, retain_cluster_first
from scripts.recover_prediction_timeline import annotation_candidates, get_channel_names


def plan_hh_windows(onset, sph, sop, records, target_path, ictal_intervals=(), negative_intervals=(), step=5):
    """Allow a clip to join truly contiguous EDFs, never to compress a real gap."""
    windows, missing, ictal, negative = [], [], 0, 0
    sources = sorted((record for record in records if record["group"] != "unseizure"),
                     key=lambda record: (record["path"] != target_path,
                                         record["group"] != "seizure-supplement", record["path"]))
    count = int(sop / step)
    target = next(record for record in sources if record["path"] == target_path)
    cutoff_in_target = (onset - target["start_epoch"]) - sph
    cutoff = target["start_epoch"] + np.floor(cutoff_in_target * 256 + 1e-4) / 256
    for grid in range(count):
        left = cutoff - sop + grid * step
        right, position, fragments = left + step, left, []
        while position < right - 1e-7:
            candidates = [record for record in sources if record["start_epoch"] <= position + 1e-7
                          and record["start_epoch"] + record["duration_sec"] > position + 1e-7]
            if not candidates:
                break
            source = candidates[0]
            end = min(right, source["start_epoch"] + source["duration_sec"])
            # Switch to the target EDF exactly at its own start, discarding a
            # duplicate last record in predecessor exports when clocks overlap.
            preferred_starts = [record["start_epoch"] for record in sources[:sources.index(source)]
                                if position + 1e-7 < record["start_epoch"] < end - 1e-7]
            if preferred_starts:
                end = min(preferred_starts)
            fragments.append({"source_file": source["path"], "source_identity": source["identity"],
                              "source_start_sec": position - source["start_epoch"],
                              "source_end_sec": end - source["start_epoch"]})
            position = end
        if position < right - 1e-7:
            missing.append({"grid_index": grid, "window_start_sec": left - onset,
                            "window_end_sec": right - onset, "reason": "real source gap"})
            continue
        if any(left < end and right > start for start, end in ictal_intervals):
            ictal += 1
            continue
        if any(left < end and right > start for start, end in negative_intervals):
            negative += 1
            continue
        windows.append({"grid_index": grid, "window_start_sec": left - onset,
                        "window_end_sec": right - onset, "fragments": fragments})
    return {"windows": windows, "expected_window_count": count, "available_window_count": len(windows),
            "available_duration_sec": len(windows) * step, "missing_duration_sec": sop - len(windows) * step,
            "complete_interval": len(windows) == count, "missing_windows": missing,
            "rejected_ictal_windows": ictal, "rejected_interictal_overlap_windows": negative,
            "time_quantization": {"method": "floor_sph_cutoff_to_source_256hz_grid",
                                  "maximum_earlier_start_sec": 1 / 256,
                                  "cutoff_rounding_offset_sec": cutoff - (onset - sph)}}


def policy_inputs(args, source_folds):
    comparison_path = args.experiment_root / "source_annotation_comparison.json"
    if not comparison_path.is_file():
        raise ValueError("Run scripts/audit_hh_source_annotations.py before HH preparation")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    for snapshot in comparison["source_annotation_snapshots"]:
        if file_identity(snapshot["path"]) != snapshot:
            raise ValueError("The HH EDF annotation snapshot changed")
        value = json.loads(Path(snapshot["path"]).read_text(encoding="utf-8"))
        if file_identity(value["recipe"]["source"]["path"]) != value["recipe"]["source"]:
            raise ValueError("The HH source EDF changed after its annotation audit")
    policy_path = args.experiment_root / "data_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8")) if policy_path.is_file() else None
    if policy and policy.get("confirmed") is True:
        if policy.get("onset_policy") not in {"edf_preferred", "legacy_table", "patient6_first_edf_only"}:
            raise ValueError("Unknown confirmed HH onset policy")
        if policy.get("annotation_comparison_identity") != file_identity(comparison_path):
            raise ValueError("The confirmed HH policy belongs to a different source annotation audit")
        if policy.get("additional_event_policy") not in {"exclude_all_flagged", "exclude_confirmed_only", "exclude_pending_flagged", "retain_original_targets"}:
            raise ValueError("Confirm how to handle additional HH seizure labels before preparation")
        exclusions = []
        for row in comparison["folds"]:
            events = row["events_inside_new_positive"]
            confirmed_events = [event for event in events if not any(
                mark in event["description"] for mark in ("?", "\u00bf", "\uff1f"))]
            if (events and policy["additional_event_policy"] != "retain_original_targets"
                    and (policy["additional_event_policy"] != "exclude_confirmed_only" or confirmed_events)):
                exclusions.append({"patient_id": row["patient_id"], "fold_id": row["fold_id"],
                                   "events": events, "reason": policy["additional_event_policy"]})
        policy = {**policy, "excluded_folds": exclusions}
        return policy, comparison, file_identity(policy_path)
    path = args.experiment_root / "folds.json"
    if not path.is_file():
        replace_json(path, {"dataset": "HH", "sph_sec": 300, "sop_sec": 900,
            "status": "pending_hh_annotation_policy", "source_patient_ids": [1, 2, 3, 4, 5, 6],
            "source_fold_ids": {str(pid): source_folds[str(pid)] for pid in (1, 2, 3, 4, 5, 6)},
            "patient_folds": {}, "prepared_fold_count": 0,
            "reason": "Confirm the extra sub-sz labels in patient2 folds1/3 and the HH onset source before preparing final arrays",
            "annotation_comparison_identity": file_identity(comparison_path)})
    if not args.audit_only:
        raise ValueError("HH seizure-label/onset policy is not confirmed; no final arrays or ready training manifest were published")
    return None, comparison, None


def resolve_onset(patient_id, fold_id, manual_onset, comparison, policy):
    if policy is None or policy["onset_policy"] == "legacy_table":
        return manual_onset
    if policy["onset_policy"] == "patient6_first_edf_only" and (patient_id, fold_id) != (6, 0):
        return manual_onset
    row = next(row for row in comparison["folds"] if (row["patient_id"], row["fold_id"]) == (patient_id, fold_id))
    nearby = row["nearby_edf_events"]
    return min(nearby, key=lambda event: abs(event["onset_sec"] - manual_onset))["onset_sec"] if nearby else manual_onset


def verify_channel_order(args, patient_id, original, first_header):
    """Recover the legacy array axis order from every informative EEG channel."""
    from scipy.signal import butter, sosfiltfilt
    requested = get_channel_names(patient_id, CHANNELS[patient_id], "HH")
    if len(requested) == CHANNELS[patient_id]:
        names = [name for name in first_header["labels"] if name in requested]
    else:
        # Current patient 2 is hh02 (102 signals); the historical helper's
        # patient-2 list belongs to a different recording with more channels.
        # Accept the full EDF signal order only after checking it against the
        # already waveform-verified saved arrays below.
        names = [name for name in first_header["labels"] if name != "EDF Annotations"]
    if len(names) != CHANNELS[patient_id]:
        raise ValueError("No candidate HH channel order matches the saved array width")
    path = args.experiment_root / "channel_orders" / ("patient{}.json".format(patient_id))
    recipe = {"version": 1, "channel_names": names, "arrays": original["array_files"],
              "annotation": original["verification"]["preictal_annotation"],
              "interictal_source_files": sorted({segment["source_file"] for segment in original["segments"]
                                                  if segment["phase"] == "interictal"})}
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["recipe"] != recipe:
            raise ValueError("HH verified channel-order inputs changed")
        return names, file_identity(path)
    checks, probes = [], []
    phases = ("preictal", "interictal") if "preictal" in original["array_files"] else ("interictal",)
    phase_best = {phase: np.full(len(names), -np.inf) for phase in phases}
    annotation = original["verification"]["preictal_annotation"]
    pre = np.load(original["array_files"]["preictal"]["path"], mmap_mode="r") if "preictal" in phases else None
    inter = np.load(original["array_files"]["interictal"]["path"], mmap_mode="r")
    if pre is not None:
        for row in sorted({3, len(pre) // 2, len(pre) - 4}):
            probes.append(("preictal", row, annotation["source_file"], annotation["source_window_start_sec"][row],
                           annotation["source_window_end_sec"][row]))
    segments = [segment for segment in original["segments"] if segment["phase"] == "interictal"]
    for segment in (segments[0], segments[len(segments) // 2], segments[-1]):
        probes.append(("interictal", segment["sample_indices"][0], segment["source_file"],
                       segment["window_start_sec"][0], segment["window_end_sec"][0]))
    sos = butter(4, [4, 40], btype="bandpass", fs=args.sfreq, output="sos")
    for phase, row, source_path, left, right in probes:
        array = pre if phase == "preictal" else inter
        saved = np.asarray(array[row], dtype=float)
        if saved.shape[-1] == len(names):
            saved = saved.T
        reference, fs = read_edf_channels(edf_header(source_path), names, left, right)
        if fs != args.sfreq or reference.shape != saved.shape:
            raise ValueError("HH channel-order verification needs matching source sample grids")
        first = sosfiltfilt(sos, saved)[:, 64:-64]
        second = sosfiltfilt(sos, reference)[:, 64:-64]
        first -= first.mean(axis=1, keepdims=True)
        second -= second.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
        informative = norms > 1e-24
        correlations = np.sum(first[informative] * second[informative], axis=1) / norms[informative]
        if not len(correlations) or not np.all(np.isfinite(correlations)):
            raise ValueError("HH channel-order probe contains no informative finite EEG")
        phase_best[phase][informative] = np.maximum(phase_best[phase][informative], correlations)
        checks.append({"phase": phase, "saved_row": row, "source_file": source_path,
                       "source_start_sec": left, "minimum_channel_correlation": float(np.min(correlations)),
                       "median_channel_correlation": float(np.median(correlations)),
                       "informative_channel_count": int(np.sum(informative))})
    # A channel's axis is fixed across a recording. A near-flat 5s probe may
    # expose only quantization/filter residue, so verify each informative axis
    # with the strongest of the three separated probes in EACH data phase.
    phase_checks = {}
    for phase, best in phase_best.items():
        informative = np.isfinite(best)
        if np.any(best[informative] < 0.9):
            raise ValueError("HH {} channel order lacks a confirming raw EEG probe: {}".format(
                phase, [names[i] for i in np.flatnonzero(informative & (best < 0.9))]))
        phase_checks[phase] = {"minimum_confirming_channel_correlation": float(np.min(best[informative])),
                               "flat_channel_names": [names[i] for i in np.flatnonzero(~informative)]}
    checked_write_json(path, {"recipe": recipe, "verified": True, "raw_waveform_checks": checks,
                              "channel_axis_verification": phase_checks})
    return names, file_identity(path)


def plan_patient(args, patient_id, patient_name, fold_ids, data_root):
    patient_root = data_root / patient_name
    records = []
    for group in ("seizure", "seizure-supplement", "unseizure"):
        for path in sorted((patient_root / group).glob("*.edf")):
            records.append({**edf_header(path), "group": group})
    seizure_records = sorted((record for record in records if record["group"] == "seizure"),
                             key=lambda record: record["path"])
    if len(seizure_records) != len(fold_ids):
        raise ValueError("HH source EDF count differs from the configured original folds")
    originals = [load_timeline(args.legacy_timeline_root / "HH" / ("patient{}".format(patient_id)) /
                               ("fold{}.json".format(fold))) for fold in fold_ids]
    annotation_candidates_for_patient = annotation_candidates(patient_id, len(fold_ids), "HH")
    candidates = [(source, times) for source, times in annotation_candidates_for_patient
                  if all(times[fold][0] == old["verification"]["preictal_annotation"]["annotated_onset_sec_in_source"]
                         and annotation_source_identity(source) == old["verification"]["preictal_annotation"]["annotation_source"]
                         for fold, old in zip(fold_ids, originals))]
    if len(candidates) != 1:
        raise ValueError("No unique waveform-verified HH seizure annotation table")
    annotation_source, manual_annotations = candidates[0]
    annotations = [(resolve_onset(patient_id, fold, start, args.annotation_comparison, args.data_policy), end)
                   for fold, (start, end) in enumerate(manual_annotations)]
    effective_source = annotation_source
    if args.data_policy is not None:
        snapshot = {"dataset": "HH", "patient_id": patient_id, "verified": True,
                    "original_annotation_source": annotation_source_identity(annotation_source),
                    "policy": args.policy_identity,
                    "annotation_comparison": file_identity(args.experiment_root / "source_annotation_comparison.json"),
                    "source_files": [record["identity"] for record in seizure_records],
                    "manual_annotations": [list(pair) for pair in manual_annotations],
                    "effective_annotations": [list(pair) for pair in annotations]}
        effective_source = args.experiment_root / "source_annotations" / "HH" / (
            "patient{}_effective_{}.json".format(patient_id, json_digest(snapshot)[:12]))
        checked_write_json(effective_source, snapshot)
    names, channel_order_identity = verify_channel_order(args, patient_id, originals[0], seizure_records[0])
    for record in records:
        if not set(names).issubset(record["labels"]):
            raise ValueError("A source EDF is missing selected HH channels: {}".format(record["path"]))
    positive_ranges = {}
    for record, (start, end) in zip(seizure_records, annotations):
        left, right = max(0, start - args.sph_second - args.sop_second), min(record["duration_sec"], start - args.sph_second)
        if right > left:
            positive_ranges.setdefault(record["path"], []).append([left, right])
    clock_recipe = {"records": [record["identity"] for record in records], "channels": names[:4], "version": 3,
                    "fingerprint_rate_hz": 64, "clock_resolution_hz": 256, "positive_ranges": positive_ranges}
    clock_path = args.experiment_root / "source_clocks" / (
        "patient{}_{}.json".format(patient_id, json_digest(clock_recipe)[:12]))
    if clock_path.is_file():
        clocks = json.loads(clock_path.read_text(encoding="utf-8"))
        if clocks["recipe"] != clock_recipe:
            raise ValueError("HH source-clock inputs changed")
    else:
        clocks = {"recipe": clock_recipe, "negative_clocks": recover_negative_clocks(
            records, names, cache_dir=args.experiment_root / "source_clocks" / "fingerprints",
            positive_ranges=positive_ranges)}
        checked_write_json(clock_path, clocks)
    negative_intervals = [(clock["start_epoch"], clock["start_epoch"] + next(
        record["duration_sec"] for record in records if record["path"] == clock["source_file"]))
        for clock in clocks["negative_clocks"] if clock["status"] == "waveform_aligned_crop"]
    ictal_intervals = [(record["start_epoch"] + start, record["start_epoch"] + end)
                       for record, (start, end) in zip(seizure_records, annotations)]
    plans = []
    for fold, old in zip(fold_ids, originals):
        target = seizure_records[fold]
        annotation = old["verification"]["preictal_annotation"]
        if Path(annotation["source_file"]).resolve() != Path(target["path"]):
            raise ValueError("HH fold source identity differs from the verified legacy timeline")
        onset = target["start_epoch"] + annotations[fold][0]
        planned = plan_hh_windows(onset, args.sph_second, args.sop_second, records, target["path"],
                                  ictal_intervals, negative_intervals, args.step)
        planned.update({"dataset": "HH", "patient_id": patient_id, "patient_name": patient_name,
                        "fold_id": fold, "channels": CHANNELS[patient_id], "sample_rate_hz": args.sfreq,
                        "channel_names": names, "channel_order_identity": channel_order_identity,
                        "step_sec": args.step, "window_sec": args.step,
                        "sph_sec": args.sph_second, "sop_sec": args.sop_second,
                        "target_source_file": target["path"], "target_onset_epoch": onset,
                        "annotated_onset_sec": annotations[fold][0],
                        "manual_onset_sec": manual_annotations[fold][0],
                        "annotation_source": annotation_source_identity(effective_source),
                        "source_clock_identity": file_identity(clock_path),
                        "legacy_timeline_path": str((args.legacy_timeline_root / "HH" /
                            ("patient{}".format(patient_id)) / ("fold{}.json".format(fold))).resolve()),
                        "preprocessing": "verified HH channel order; 60/120Hz order-6 zero-phase IIR notches; 1Hz order-6 zero-phase IIR highpass; 30s past context; source ends at the SOP cutoff without reading SPH; 256Hz; float32 volts"})
        comparison = next(row for row in args.annotation_comparison["folds"]
                          if (row["patient_id"], row["fold_id"]) == (patient_id, fold))
        planned["additional_source_events"] = copy.deepcopy(comparison["events_inside_new_positive"])
        planned["additional_event_policy"] = (args.data_policy["additional_event_policy"]
                                               if args.data_policy is not None else "unconfirmed")
        plans.append(planned)
    for first_index, first in enumerate(plans):
        a = first["target_onset_epoch"]
        for second in plans[first_index + 1:]:
            b = second["target_onset_epoch"]
            overlap = max(0.0, min(a - args.sph_second, b - args.sph_second) -
                          max(a - args.sph_second - args.sop_second, b - args.sph_second - args.sop_second))
            if overlap:
                first.setdefault("overlapping_folds", []).append({"fold_id": second["fold_id"], "overlap_sec": overlap})
                second.setdefault("overlapping_folds", []).append({"fold_id": first["fold_id"], "overlap_sec": overlap})
    return plans


def filtered_interval(header, names, left, right, fs):
    """Bound memory to the requested source interval plus filter context."""
    import mne
    context_left = max(0, int(np.floor(left)) - 30)
    # Do not feed any EEG from the final SPH into preprocessing either.
    context_right = min(header["duration_sec"], right)
    data, original_fs = read_edf_channels(header, names, context_left, context_right)
    with mne.use_log_level("ERROR"):
        for frequency in (60, 120):
            data = mne.filter.notch_filter(data, original_fs, frequency, method="iir",
                                          iir_params=dict(order=6, ftype="butter"), copy=False)
        data = mne.filter.filter_data(data, original_fs, 1.0, None, method="iir",
                                      iir_params=dict(order=6, ftype="butter"), copy=False)
        if original_fs != fs:
            data = mne.filter.resample(data, up=fs, down=original_fs, npad="auto")
    return data.T, context_left


def positive_segments(plan, interictal_count):
    segments = []
    for row, window in enumerate(plan["windows"]):
        sources = tuple(piece["source_file"] for piece in window["fragments"])
        if (not segments or tuple(segments[-1]["source_files"]) != sources
                or abs(segments[-1]["window_end_sec"][-1] - window["window_start_sec"]) > 1e-7):
            segments.append({"phase": "preictal", "record_id": "preictal_fold{}_part{}".format(plan["fold_id"], len(segments)),
                             "clock": "seconds_relative_to_annotated_target_seizure_onset", "seizure_onset_sec": 0.0,
                             "source_file": sources[0], "source_files": list(sources),
                             "sample_indices": [], "window_start_sec": [], "window_end_sec": []})
        segments[-1]["sample_indices"].append(interictal_count + row)
        for key in ("window_start_sec", "window_end_sec"):
            segments[-1][key].append(window[key])
    return segments


def verify_positives(raw_array, plan, names):
    from scipy.signal import butter, resample_poly, sosfiltfilt
    fs, checks = plan["sample_rate_hz"], []
    sos = butter(4, [4, 40], btype="bandpass", fs=fs, output="sos")
    segments = positive_segments(plan, 0)
    rows = sorted({row for segment in segments for row in (
        segment["sample_indices"][0], segment["sample_indices"][len(segment["sample_indices"]) // 2],
        segment["sample_indices"][-1])})
    for row in rows:
        pieces = []
        for fragment in plan["windows"][row]["fragments"]:
            reference, original_fs = read_edf_channels(edf_header(fragment["source_file"]), names[:4],
                                                       fragment["source_start_sec"], fragment["source_end_sec"])
            if original_fs != fs:
                reference = resample_poly(reference, fs, int(original_fs), axis=-1)
            pieces.append(reference)
        reference = np.concatenate(pieces, axis=-1)
        saved = np.asarray(raw_array[row, :, :4], dtype=float).T
        if reference.shape != saved.shape:
            raise ValueError("HH raw check did not preserve the source window length")
        first, second = sosfiltfilt(sos, saved)[:, 64:-64], sosfiltfilt(sos, reference)[:, 64:-64]
        correlations = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(first, second)]
        correlation = float(np.median(correlations))
        if not np.isfinite(correlation) or correlation < 0.9:
            raise ValueError("HH prepared positive failed its source EEG check: {}".format(correlation))
        gain = float(np.median(np.std(first, axis=-1) / np.std(second, axis=-1)))
        if not 0.8 < gain < 1.2:
            raise ValueError("HH source and saved EEG have inconsistent physical units")
        checks.append({"saved_row": row, "median_channel_correlation": correlation,
                       "bandpass_amplitude_ratio": gain, "source_fragments": plan["windows"][row]["fragments"]})
    return checks


def prepare_fold(args, plan, data_root):
    pid, fold, channels = plan["patient_id"], plan["fold_id"], plan["channels"]
    base = data_root / plan["patient_name"] / data_folder_name(15, args.step, channels, args.sph_second)
    base.mkdir(parents=True, exist_ok=True)
    raw_path, stft_path = base / ("preictal{}.npy".format(fold)), base / ("preictal_stft{}.npy".format(fold))
    receipt_path = base / ("prepared_fold{}.json".format(fold))
    timeline_path = args.experiment_root / "timelines" / "HH" / ("patient{}".format(pid)) / ("fold{}.json".format(fold))
    recipe = json_digest(plan)
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt["recipe_sha256"] != recipe or any(file_identity(item["path"]) != item for item in receipt["generated_files"]):
            raise ValueError("Previously prepared HH inputs or outputs changed")
        load_timeline(timeline_path)
        return "cached"
    if any(path.exists() for path in (raw_path, stft_path, timeline_path)):
        raise FileExistsError("An incomplete HH preparation already exists; preserve it for inspection")
    names = plan["channel_names"]
    raw_array = np.empty((len(plan["windows"]), args.step * args.sfreq, channels), dtype=np.float32)
    fragments = [(row, fragment) for row, window in enumerate(plan["windows"]) for fragment in window["fragments"]]
    for source in dict.fromkeys(fragment["source_file"] for row, fragment in fragments):
        source_fragments = [(row, fragment) for row, fragment in fragments if fragment["source_file"] == source]
        header = edf_header(source)
        if any(header["identity"] != fragment["source_identity"] for row, fragment in source_fragments):
            raise ValueError("HH source EEG changed after planning")
        data, offset = filtered_interval(header, names, min(f["source_start_sec"] for row, f in source_fragments),
                                          max(f["source_end_sec"] for row, f in source_fragments), args.sfreq)
        for row, fragment in source_fragments:
            parts = plan["windows"][row]["fragments"]
            part = parts.index(fragment)
            dest = round(sum(f["source_end_sec"] - f["source_start_sec"] for f in parts[:part]) * args.sfreq)
            left = round((fragment["source_start_sec"] - offset) * args.sfreq)
            right = round((fragment["source_end_sec"] - offset) * args.sfreq)
            raw_array[row, dest:dest + right - left] = data[left:right]
        del data
    waveform_checks = verify_positives(raw_array, plan, names)
    from EEG_preprocess.offline_stft_precompute import compute_stft_batch_chb_style
    stft = compute_stft_batch_chb_style(raw_array.transpose(0, 2, 1), fs=args.sfreq)
    if not np.all(np.isfinite(raw_array)) or not np.all(np.isfinite(stft)):
        raise ValueError("HH preparation produced nonfinite data")
    np.save(raw_path, raw_array, allow_pickle=False)
    np.save(stft_path, stft, allow_pickle=False)
    old = load_timeline(plan["legacy_timeline_path"])
    timeline = {
        "timeline_version": 1, "verified": True, "preictal_annotation_verified": True, "dataset": "HH",
        "patient_id": pid, "outer_fold_id": fold, "sample_rate_hz": args.sfreq,
        "step_sec": args.step, "clip_duration_sec": args.step,
        "interictal_count": old["interictal_count"], "preictal_count": len(raw_array),
        "preictal_definition": {"sph_sec": args.sph_second, "sop_sec": args.sop_second,
                                "label_interval": "[onset-SPH-SOP, onset-SPH)",
                                "additional_event_policy": plan.get("additional_event_policy", "unspecified")},
        "additional_source_events": plan.get("additional_source_events", []),
        "time_quantization": plan["time_quantization"],
        "array_files": {"interictal": old["array_files"]["interictal"], "preictal": file_identity(raw_path)},
        "verification": {"interictal_source_timeline": file_identity(plan["legacy_timeline_path"]),
                         "source_clock_identity": plan["source_clock_identity"],
                         "channel_order_identity": plan["channel_order_identity"],
                         "preictal_annotation": {"annotation_source": plan["annotation_source"],
                             "source_file": plan["target_source_file"], "annotated_onset_sec_in_source": plan["annotated_onset_sec"],
                             "raw_waveform_checks": waveform_checks, "recipe_sha256": recipe}},
        "membership_policy": "original interictal membership and verified local source clocks; new SPH/SOP positives; real source gaps retained",
        "segments": [copy.deepcopy(segment) for segment in old["segments"] if segment["phase"] == "interictal"]
                    + positive_segments(plan, old["interictal_count"]),
    }
    validate_timeline(timeline, old["interictal_count"], len(raw_array))
    checked_write_json(timeline_path, timeline)
    checked_write_json(receipt_path, {"recipe_sha256": recipe, "positive_window_count": len(raw_array),
        "positive_duration_sec": len(raw_array) * args.step,
        "generated_files": [file_identity(raw_path), file_identity(stft_path), file_identity(timeline_path)]})
    return "prepared"


def write_references(args, plans, data_root):
    for pid in sorted({plan["patient_id"] for plan in plans}):
        patient = [plan for plan in plans if plan["patient_id"] == pid]
        files = {}
        for plan in patient:
            fold = plan["fold_id"]
            old = load_timeline(plan["legacy_timeline_path"])
            old_base = Path(old["array_files"].get("preictal", old["array_files"]["interictal"])["path"]).parent
            for phase in ("interictal", "ictal"):
                files["{}{}".format(phase, fold)] = file_identity(old_base / ("{}{}.npy".format(phase, fold)))
                files["{}_stft{}".format(phase, fold)] = file_identity(stft_array_path(old_base, phase, fold))
        base = data_root / patient[0]["patient_name"] / data_folder_name(15, args.step, patient[0]["channels"], args.sph_second)
        checked_write_json(base / "array_references.json", {
            "version": 1, "dataset": "HH", "sph_sec": args.sph_second, "sop_sec": args.sop_second,
            "policy": "read-only references; original arrays are not rewritten", "files": files})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient_ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--data_root", type=Path)
    parser.add_argument("--experiment_root", type=Path, default=ROOT / "experiments" / "HH_sph300_sop900")
    parser.add_argument("--legacy_timeline_root", type=Path, default=ROOT / "evaluation" / "timelines_annotated")
    parser.add_argument("--sph_second", type=float, default=300)
    parser.add_argument("--sop_second", type=float, default=900)
    parser.add_argument("--sfreq", type=int, default=256)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--audit_only", action="store_true")
    parser.add_argument("--short_record_policy", choices=("error", "complete"), default="error")
    parser.add_argument("--cluster_policy", choices=("error", "first"), default="error")
    args = parser.parse_args(argv)
    default_root = ROOT / "experiments" / "HH_sph300_sop900"
    if args.experiment_root.resolve() == default_root.resolve():
        args.experiment_root = hh_experiment_root(ROOT, args.sph_second, args.sop_second, args.patient_ids)
    settings_path = args.experiment_root / "preparation_settings.json"
    if settings_path.is_file() and args.legacy_timeline_root.resolve() == (ROOT / "evaluation/timelines_annotated").resolve():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        args.legacy_timeline_root = Path(settings["legacy_timeline_root"])
    if (args.sph_second != 300 or args.sop_second != 900 or args.sfreq != 256 or args.step != 5):
        parser.error("This audited HH preparation uses SPH=300s, SOP=900s, 256Hz and 5s clips")
    names, source_folds, configured_root = read_dataset_configuration("HH")
    data_root = args.data_root or configured_root
    args.experiment_root.mkdir(parents=True, exist_ok=True)
    args.data_policy, args.annotation_comparison, args.policy_identity = policy_inputs(args, source_folds)
    plans = []
    for pid in args.patient_ids:
        patient = plan_patient(args, pid, names[str(pid)], source_folds[str(pid)], data_root)
        plans.extend(patient)
        print("patient {}: {} complete, {} incomplete".format(pid, sum(p["complete_interval"] for p in patient),
                                                             sum(not p["complete_interval"] for p in patient)), flush=True)
    audit = {"dataset": "HH", "sph_sec": 300, "sop_sec": 900, "expected_fold_count": len(plans),
             "complete_fold_count": sum(p["complete_interval"] for p in plans), "plans": plans,
             "annotation_policy_status": "confirmed" if args.data_policy is not None else "pending"}
    replace_json(args.experiment_root / "data_preparation_audit.json", audit)
    if args.audit_only:
        return 0
    if any(not plan["complete_interval"] for plan in plans) and args.short_record_policy == "error":
        raise ValueError("Incomplete HH preictal intervals require an explicit policy; inspect the audit")
    if any(plan.get("overlapping_folds") for plan in plans) and args.cluster_policy == "error":
        raise ValueError("Overlapping HH positives require an explicit cluster policy; inspect the audit")
    selected = [plan for plan in plans if plan["complete_interval"]]
    excluded_by_policy = {(row["patient_id"], row["fold_id"]) for row in args.data_policy.get("excluded_folds", [])}
    selected = [plan for plan in selected if (plan["patient_id"], plan["fold_id"]) not in excluded_by_policy]
    dropped = []
    if args.cluster_policy == "first":
        selected, dropped = retain_cluster_first(selected, plans, {
            (plan["patient_id"], plan["fold_id"]): plan["target_onset_epoch"] for plan in plans})
    write_references(args, plans, data_root)
    for plan in selected:
        status = prepare_fold(args, plan, data_root)
        print("{} patient {} fold {}: {} windows".format(status, plan["patient_id"], plan["fold_id"],
                                                         plan["available_window_count"]), flush=True)
    patient_folds = {str(pid): [plan["fold_id"] for plan in selected if plan["patient_id"] == pid]
                     for pid in args.patient_ids}
    manifest = {
        "dataset": "HH", "sph_sec": 300, "sop_sec": 900, "status": "ready",
        "prepared_fold_count": len(selected),
        "short_record_policy": args.short_record_policy, "cluster_policy": args.cluster_policy,
        "cluster_excluded_folds": dropped, "source_patient_ids": args.patient_ids,
        "annotation_policy": {"onset_policy": args.data_policy["onset_policy"],
                              "additional_event_policy": args.data_policy["additional_event_policy"]},
        "retained_annotated_folds": [{"patient_id": plan["patient_id"], "fold_id": plan["fold_id"],
                                      "events": plan["additional_source_events"]}
                                     for plan in selected if plan.get("additional_source_events")],
        "source_fold_ids": {str(pid): source_folds[str(pid)] for pid in args.patient_ids},
        "patient_folds": {pid: ids for pid, ids in patient_folds.items() if len(ids) >= 3},
        "unavailable_patients": {pid: {"usable_folds": ids, "reason": "fewer than three complete seizures"}
                                 for pid, ids in patient_folds.items() if len(ids) < 3},
        "excluded_folds": [{"patient_id": plan["patient_id"], "fold_id": plan["fold_id"],
                            "available_duration_sec": plan["available_duration_sec"],
                            "reason": ("excluded by confirmed annotation policy" if (plan["patient_id"], plan["fold_id"]) in excluded_by_policy
                                       else "incomplete or overlapping positive interval")} for plan in plans if plan not in selected],
        "source_annotation_overrides": list({item["path"]: item for plan in plans for item in (
            plan["source_clock_identity"], plan["channel_order_identity"], plan["annotation_source"])}.values())
            + [args.policy_identity, file_identity(args.experiment_root / "source_annotation_comparison.json")],
    }
    manifest_path = args.experiment_root / "folds.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if previous != manifest:
        if previous is not None and previous.get("status") == "ready":
            raise FileExistsError("A ready HH experiment is immutable; use a new data/experiment directory")
        replace_json(manifest_path, manifest)
    print("HH preparation ready: {} patients, {} outer folds, {} nested checkpoints/model".format(
        len(manifest["patient_folds"]), sum(map(len, manifest["patient_folds"].values())),
        sum(len(ids) * (len(ids) - 1) for ids in manifest["patient_folds"].values())), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
