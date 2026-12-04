"""Validation calibration and auditable per-checkpoint prediction reports."""

import csv
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from EEG_eval.joint_calibration import (THRESHOLD_ORDER, joint_protocol_metadata,
                                         select_pooled_alarm_parameters, select_validation_alarm_parameters)
from EEG_eval.ordered_interictal import INTERICTAL_CLOCK, with_ordered_interictal, with_ordered_stft
from EEG_eval.prediction_protocol import (
    DEFAULT_MODELS, DEFAULT_PATIENTS, PredictionProtocol, canonical_model_name, evaluate_prepared_segments,
    file_identity, interictal_duration_sec, json_digest, load_timeline, prepare_segments, unique_model_names,
)
from EEG_eval.revision_inference import CheckpointInference, DatasetCache, STFT_MODELS
from EEG_utils.eeg_utils import GetSeizureList, GetPatientList
from EEG_eval.data_configuration import folds_for_args, hh_patient_args, validate_dataset_timing


def write_csv(path, rows, empty_headers=()):
    headers = list(dict.fromkeys(key for row in rows for key in row)) or list(empty_headers)
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float("nan")


def summarize(values, seed, n_bootstrap):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), float("nan"), float("nan")
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    if len(values) == 1:
        return mean, std, mean, mean
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), size=(n_bootstrap, len(values)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return mean, std, float(low), float(high)


def inference_cache_configuration(args):
    """Separate cached scores when code, environment, or batch settings change."""
    project = Path(__file__).resolve().parents[1]
    source_files = {
        project / "EEG_utils" / "eeg_utils.py",
        project / "EEG_dataset" / "dataset_test.py",
        project / "EEG_dataset" / "array_paths.py",
        project / "EEG_eval" / "data_configuration.py",
    }
    source_files.update(Path(path) for path in getattr(args, "inference_extra_source_files", ()))
    for directory in ("model", "model/TA_STS_ConvNet", "model/STS_HGCN_AL"):
        source_files.update((project / directory).glob("*.py"))
        source_files.update((project / directory).glob("*.mat"))
    source_files.update(project.glob("*.mat"))
    settings = {
        "requested_batch_size": args.batch_size,
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "device": "cuda:{}".format(args.device_number) if args.using_cuda else "cpu",
        "device_name": torch.cuda.get_device_name(args.device_number) if args.using_cuda else "cpu",
        "source_code_and_fixed_model_assets": [file_identity(path) for path in sorted(source_files)],
    }
    return Path(args.score_cache_dir) / json_digest(settings), settings


def checkpoint_metrics(probability, n_interictal):
    target = np.concatenate((np.zeros(n_interictal, dtype=int), np.ones(len(probability) - n_interictal, dtype=int)))
    predicted = np.asarray(probability) >= 0.5
    tp = int(np.sum(predicted & (target == 1)))
    fn = int(np.sum(~predicted & (target == 1)))
    tn = int(np.sum(~predicted & (target == 0)))
    fp = int(np.sum(predicted & (target == 0)))
    return {
        "window_TP": tp, "window_FN": fn, "window_TN": tn, "window_FP": fp,
        "window_sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "window_specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "window_accuracy": (tp + tn) / len(target),
        "window_auc": float(roc_auc_score(target, probability)) if len(np.unique(target)) == 2 else float("nan"),
        "window_classification_threshold": 0.5,
    }


def checkpoint_row(identity, checkpoint_path, threshold, result, metrics, protocol, infer_time):
    def times(events):
        return ",".join("{:.6f}".format(event["time_sec"]) for event in events)

    def refs(events):
        return json.dumps([
            {"record": event["source_record"], "time_sec": event["time_sec"]} for event in events
        ], ensure_ascii=False)

    classifications = [event["classification"] for event in result["invalid_preictal_alarms"]]
    return {
        **identity,
        "checkpoint_path": str(checkpoint_path),
        "threshold": threshold,
        "protocol_version": protocol.metadata()["protocol_version"],
        "true_alarm_count": int(result["true_alarm_count"]),
        "false_alarm_count": int(result["false_alarm_count"]),
        "missed_seizure": int(result["missed_seizures"]),
        "event_sensitivity": int(result["seizure_sensitivity"]),
        "true_alarm_times_sec": times(result["true_alarms"]),
        "false_alarm_times_sec": times(result["false_alarms"]),
        "true_alarm_refs": refs(result["true_alarms"]),
        "false_alarm_refs": refs(result["false_alarms"]),
        "invalid_preictal_alarm_count": len(classifications),
        "late_preictal_alarm_count": classifications.count("late_preictal"),
        "early_preictal_alarm_count": classifications.count("early_preictal"),
        "duplicate_preictal_alarm_count": classifications.count("duplicate_preictal"),
        "interictal_duration_sec": result["interictal_duration_sec"],
        "interictal_duration_hour": result["interictal_duration_hour"],
        "fpr_per_hour": result["fpr_h"],
        "prediction_lead_time_sec": result["prediction_lead_time_sec"],
        "interictal_segment_count": result["interictal_segment_count"],
        "preictal_segment_count": result["preictal_segment_count"],
        "moving_average_length": protocol.moving_average_length,
        "persistence_second": protocol.persistence_sec,
        "sph_second": protocol.sph_sec, "sop_second": protocol.sop_sec,
        "refractory_second": protocol.refractory_sec,
        "interictal_alarm_clock": "seconds_from_source_EDF_start",
        "preictal_alarm_clock": "seconds_relative_to_target_seizure_onset",
        "inference_seconds_per_window": infer_time,
        "p_value_status": "disabled",
        **metrics,
    }


MEAN_METRICS = {
    "event_sensitivity": "event_sensitivity",
    "fpr_per_hour": "fpr_per_hour",
    "prediction_lead_time_sec": "prediction_lead_time_sec_detected_only",
    "window_sensitivity": "window_sensitivity",
    "window_specificity": "window_specificity",
    "window_accuracy": "window_accuracy",
    "window_auc": "window_auc",
    "inference_seconds_per_window": "inference_seconds_per_window",
}


def make_summaries(args, coverage, details, models, patient_ids, input_inventory=()):
    fold_rows = []
    patient_rows = []
    cohort_rows = []
    fold_ids = folds_for_args(args, GetSeizureList(args.dataset_name))
    input_lookup = {(row["patient_id"], row["outer_test_id"]): row for row in input_inventory}
    for model in models:
        for patient_id in patient_ids:
            patient_folds = []
            for outer_id in fold_ids[str(patient_id)]:
                cases = [row for row in coverage if row["model"] == model and row["patient_id"] == patient_id and row["outer_test_id"] == outer_id]
                rows = [row for row in details if row["model"] == model and row["patient_id"] == patient_id and row["outer_test_id"] == outer_id]
                expected = len(fold_ids[str(patient_id)]) - 1
                complete = len(rows) == expected and all(item["status"] == "complete" for item in cases)
                row = {
                    "run_id": args.run_id, "model": model, "patient_id": patient_id,
                    "outer_test_id": outer_id,
                    "status": "complete" if complete else ("partial" if rows else "missing"),
                    "expected_checkpoints": expected, "completed_checkpoints": len(rows),
                    "mean_false_alarm_count": finite_mean([item["false_alarm_count"] for item in rows]),
                    "mean_true_alarm_count": finite_mean([item["true_alarm_count"] for item in rows]),
                    "interictal_duration_hour_unique": rows[0]["interictal_duration_hour"] if rows else float("nan"),
                    "available_interictal_duration_hour": input_lookup.get((patient_id, outer_id), {}).get("interictal_duration_hour", float("nan")),
                }
                for source, name in MEAN_METRICS.items():
                    row[name + "_mean"] = finite_mean([item[source] for item in rows])
                fold_rows.append(row)
                patient_folds.append(row)
            complete_folds = [row for row in patient_folds if row["status"] == "complete"]
            patient_complete = len(complete_folds) == len(patient_folds)
            patient_row = {
                "run_id": args.run_id, "model": model, "patient_id": patient_id,
                "status": "complete" if patient_complete else "incomplete",
                "expected_outer_folds": len(patient_folds), "completed_outer_folds": len(complete_folds),
                "summary_unit": "outer test fold, after averaging its inner-validation checkpoints",
                "ci_method": "percentile bootstrap over outer test folds; repeated checkpoints are not independent seizures",
                "mean_false_alarm_total": sum(row["mean_false_alarm_count"] for row in complete_folds) if complete_folds else float("nan"),
                "interictal_duration_hour_unique": sum(row["interictal_duration_hour_unique"] for row in complete_folds) if complete_folds else float("nan"),
            }
            duration = patient_row["interictal_duration_hour_unique"]
            patient_row["pooled_mean_fpr_per_hour"] = patient_row["mean_false_alarm_total"] / duration if math.isfinite(duration) and duration > 0 else float("nan")
            for offset, (_, name) in enumerate(MEAN_METRICS.items()):
                values = [row[name + "_mean"] for row in complete_folds]
                summary = summarize(values, args.seed + patient_id * 100 + offset, args.bootstrap_iterations)
                for suffix, value in zip(("mean", "std", "ci95_low", "ci95_high"), summary):
                    patient_row[name + "_" + suffix] = value
            patient_rows.append(patient_row)
        completed_patients = [row for row in patient_rows if row["model"] == model and row["status"] == "complete"]
        cohort_row = {
            "run_id": args.run_id, "model": model,
            "status": "complete" if len(completed_patients) == len(patient_ids) else "incomplete",
            "expected_patients": len(patient_ids), "completed_patients": len(completed_patients),
            "included_patient_ids": ",".join(str(row["patient_id"]) for row in completed_patients),
            "ci_method": "percentile bootstrap over equally weighted complete patients",
        }
        for offset, (_, name) in enumerate(MEAN_METRICS.items()):
            values = [row[name + "_mean"] for row in completed_patients]
            summary = summarize(values, args.seed + 1000000 + offset, args.bootstrap_iterations)
            for suffix, value in zip(("mean", "std", "ci95_low", "ci95_high"), summary):
                cohort_row[name + "_" + suffix] = value
        cohort_rows.append(cohort_row)
    return fold_rows, patient_rows, cohort_rows


def evaluation_timeline(path, args, patient_id, fold_id, model=None):
    ordered = getattr(args, "interictal_source", "legacy") == "val_interictal"
    timeline = load_timeline(path, verify_phases={"preictal"}) if ordered else load_timeline(path)
    validate_dataset_timing(timeline, args)
    if (timeline["dataset"], timeline["patient_id"], timeline["outer_fold_id"]) != (args.dataset_name, patient_id, fold_id):
        raise ValueError("Timeline belongs to a different dataset, patient, or fold")
    if timeline["step_sec"] != args.step_preictal:
        raise ValueError("Timeline sampling step differs from evaluation settings")
    if ordered:
        timeline = with_ordered_interictal(timeline)
        if model in STFT_MODELS:
            timeline = with_ordered_stft(timeline)
    return timeline


def run_revision(args, dataset_cache_factory=None):
    if args.dataset_name not in {"HH", "CHB"}:
        raise ValueError("Supported datasets are HH and CHB")
    interictal_source = getattr(args, "interictal_source", "legacy")
    independent = interictal_source == "val_interictal"
    if independent and dataset_cache_factory is not None:
        raise ValueError("Ordered evaluation requires the standard dataset cache")
    configured_folds = folds_for_args(args, GetSeizureList(args.dataset_name))
    defaults = ([int(key) for key in configured_folds] if getattr(args, "fold_manifest", None)
                or args.dataset_name == "CHB" else list(DEFAULT_PATIENTS))
    patient_ids = [args.patient_id] if args.patient_id is not None else (args.patient_ids or defaults)
    patient_ids = list(dict.fromkeys(patient_ids))
    unknown = set(patient_ids) - {int(key) for key in folds_for_args(args, GetSeizureList(args.dataset_name))}
    if unknown:
        raise ValueError("Unavailable {} patient IDs for this data definition: {}; inspect the fold manifest".format(
            args.dataset_name, sorted(unknown)))
    models = unique_model_names(args.models or ([args.model_name] if args.model_name else DEFAULT_MODELS))
    args.run_id = args.run_id or (("CHB_" if args.dataset_name == "CHB" else "") + datetime.now().strftime("%Y%m%d_%H%M%S"))
    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        raise ValueError("run_id must be a single directory name")
    if args.patient_id is not None and args.patient_ids is not None:
        raise ValueError("Use either --patient_id or --patient_ids")
    if args.batch_size < 1 or args.bootstrap_iterations < 1:
        raise ValueError("Batch size and bootstrap iterations must be positive")
    if args.using_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if args.using_cuda:
        torch.cuda.set_device(args.device_number)
    torch.set_num_threads(args.cpu_threads)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    protocol = PredictionProtocol(
        moving_average_length=args.moving_average_length,
        sph_sec=args.sph_second,
        sop_sec=args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60,
        refractory_sec=args.refractory_second if args.refractory_second is not None else (
            args.sph_second + (args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60)
        ),
        max_fpr_per_hour=args.max_fpr_per_hour,
    )
    if dataset_cache_factory is not None:
        args.inference_extra_source_files = getattr(dataset_cache_factory, "source_files", ())
    cache_directory, cache_settings = inference_cache_configuration(args)
    args.score_cache_dir = str(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache_metadata_path = cache_directory / "cache_settings.json"
    if cache_metadata_path.exists() and json.loads(cache_metadata_path.read_text(encoding="utf-8")) != cache_settings:
        raise ValueError("Inference-cache configuration mismatch")
    cache_metadata_path.write_text(json.dumps(cache_settings, ensure_ascii=False, indent=2), encoding="utf-8")
    output = Path(args.revision_output_dir) / args.run_id
    output.mkdir(parents=True, exist_ok=True)
    save_plots = getattr(args, "save_plots", False)
    protocol_metadata = joint_protocol_metadata(protocol, scope="per_checkpoint") if independent else joint_protocol_metadata(protocol)
    if independent:
        protocol_metadata["protocol_version"] = "causal-val-interictal-v1-checkpoint-joint-calibration"
    manifest = {
        "run_id": args.run_id, "dataset": args.dataset_name,
        "description": args.description,
        "fold_manifest": str(getattr(args, "fold_manifest", None)),
        "data_split_manifest": (json.loads(Path(args.fold_manifest).read_text(encoding="utf-8"))
                               if getattr(args, "fold_manifest", None) else None),
        "patient_ids": patient_ids, "models": models,
        "outer_fold_ids": {
            str(patient): list(folds_for_args(args, GetSeizureList(args.dataset_name))[str(patient)]) for patient in patient_ids
        },
        "checkpoint_root": str(Path(args.checkpoint_dir).resolve()),
        "timeline_root": str(Path(args.timeline_root).resolve()),
        "score_cache_directory": str(cache_directory.resolve()),
        "inference_cache_settings": cache_settings,
        "protocol": protocol_metadata,
        "evaluation_unit": ("one checkpoint for both calibration and its outer test result" if independent else
                            "one outer-fold group for calibration; one outer fold and inner checkpoint per result row"),
        "p_value_status": "disabled",
    }
    if independent:
        manifest["interictal_source"] = interictal_source
    patient_contexts = {patient: hh_patient_args(args, patient) for patient in patient_ids}
    if args.dataset_name == "HH":
        manifest["patient_data_contexts"] = {
            str(patient): {
                "fold_manifest": str(getattr(selected, "fold_manifest", None)),
                "data_split_manifest": (json.loads(Path(selected.fold_manifest).read_text(encoding="utf-8"))
                                        if getattr(selected, "fold_manifest", None) else None),
                "checkpoint_root": str(Path(selected.checkpoint_dir).resolve()),
                "timeline_root": str(Path(selected.timeline_root).resolve()),
            }
            for patient, selected in patient_contexts.items()
        }
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("This run_id already contains a different evaluation configuration")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    split_manifest = manifest["data_split_manifest"] or {}
    exclusions = [
        {"patient_id": int(pid), "kind": "unavailable_patient", "fold_id": "",
         "reason": item["reason"], "usable_fold_ids": json.dumps(item["usable_folds"])}
        for pid, item in split_manifest.get("unavailable_patients", {}).items()
    ]
    exclusions.extend({**item, "kind": "excluded_fold"} for item in split_manifest.get("excluded_folds", []))
    write_csv(output / "data_exclusions.csv", exclusions, ("patient_id", "kind", "fold_id", "reason"))
    folds = folds_for_args(args, GetSeizureList(args.dataset_name))
    input_inventory = []
    for patient_id in patient_ids:
        patient_args = patient_contexts[patient_id]
        for outer_id in folds[str(patient_id)]:
            inventory_row = {"patient_id": patient_id, "outer_test_id": outer_id, "status": "verified", "error": ""}
            try:
                path = Path(patient_args.timeline_root) / args.dataset_name / "patient{}".format(patient_id) / "fold{}.json".format(outer_id)
                timeline = evaluation_timeline(path, args, patient_id, outer_id)
                duration = interictal_duration_sec(timeline)
                inventory_row.update({
                    "interictal_window_count": timeline["interictal_count"],
                    "preictal_window_count": timeline["preictal_count"],
                    "interictal_duration_sec": duration,
                    "interictal_duration_hour": duration / 3600.0,
                    "interictal_segment_count": sum(segment["phase"] == "interictal" for segment in timeline["segments"]),
                    "timeline_path": str(path),
                })
                if independent:
                    inventory_row["interictal_array_path"] = timeline["array_files"]["interictal"]["path"]
            except Exception as error:
                inventory_row.update(status="invalid_timeline", error="{}: {}".format(type(error).__name__, error))
            input_inventory.append(inventory_row)
    write_csv(output / "input_fold_inventory.csv", input_inventory)
    coverage, details, events = [], [], []
    datasets = (dataset_cache_factory or DatasetCache)(args)
    total = sum(len(folds[str(patient)]) * (len(folds[str(patient)]) - 1) for patient in patient_ids) * len(models)
    progress = 0
    status_path = output / "run_status.json"
    status_path.write_text(json.dumps({
        "status": "running", "expected_cases": total, "processed_cases": 0,
    }), encoding="utf-8")
    for requested_model in models:
        model = canonical_model_name(requested_model)
        for patient_id in patient_ids:
            patient_args = patient_contexts[patient_id]
            checkpoint_root = Path(patient_args.checkpoint_dir) / "model" / args.dataset_name
            time_root = Path(patient_args.timeline_root) / args.dataset_name / "patient{}".format(patient_id)
            patient_folds = folds[str(patient_id)]

            def verified_timeline(fold_id):
                return evaluation_timeline(time_root / f"fold{fold_id}.json", args, patient_id, fold_id, model)

            groups = [(outer, [inner for inner in patient_folds if inner != outer]) for outer in patient_folds]
            if independent:
                groups = [(outer, [inner]) for outer, inners in groups for inner in inners]
            for outer_id, inner_ids in groups:
                if not inner_ids:
                    continue
                group, validation_data, inputs = [], [], []
                for val_id in inner_ids:
                    progress += 1
                    identity = {
                        "run_id": args.run_id, "dataset": args.dataset_name,
                        "model": requested_model, "checkpoint_model": model,
                        "patient_id": patient_id, "outer_test_id": outer_id, "inner_val_id": val_id,
                    }
                    weight = checkpoint_root / model / str(patient_id) / "patient{}_test{}_val{}.pth".format(patient_id, outer_id, val_id)
                    case = {**identity, "checkpoint_path": str(weight), "status": "pending", "error": ""}
                    group.append((identity, weight, case))
                    print("[{}/{}] {} patient {} test {} val {}".format(progress, total, requested_model, patient_id, outer_id, val_id), flush=True)
                    inference = None
                    try:
                        if not weight.is_file():
                            case["status"] = "missing_checkpoint"
                            raise FileNotFoundError("Required nested checkpoint is missing")
                        val_timeline = verified_timeline(val_id)
                        source = file_identity(weight)
                        inference = CheckpointInference(patient_args, weight, model, patient_id, datasets)
                        val_probability, _ = inference.scores(val_id, val_timeline)
                        if file_identity(weight) != source:
                            raise ValueError("Checkpoint changed during validation inference")
                        validation_data.append((val_probability, val_timeline))
                        inputs.append({
                            "inner_val_id": val_id, "checkpoint": source,
                            "validation_timeline_sha256": json_digest(val_timeline),
                            **({"validation_array_files": val_timeline["array_files"]} if independent else {}),
                        })
                    except Exception as error:
                        if case["status"] == "pending":
                            case["status"] = "error"
                        case["error"] = "{}: {}".format(type(error).__name__, error)
                    finally:
                        if inference is not None:
                            inference.close()

                try:
                    if len(validation_data) != len(inner_ids):
                        raise ValueError("Calibration requires all selected inner folds")
                    if independent:
                        val_probability, val_timeline = validation_data[0]
                        selection = select_validation_alarm_parameters(val_probability, val_timeline, protocol)
                    else:
                        selection = select_pooled_alarm_parameters(validation_data, protocol)
                    threshold = selection.threshold
                    selected_protocol = replace(protocol, persistence_sec=selection.persistence_second)
                    calibration = selection.metadata()
                    test_timeline = verified_timeline(outer_id)
                    test_digest = json_digest(test_timeline)
                    threshold_dir = output / "thresholds" / requested_model / str(patient_id)
                    threshold_dir.mkdir(parents=True, exist_ok=True)
                    parameter_source = ("checkpoint's held-out inner fold" if independent else
                                        "pooled held-out inner folds of the outer-fold group")
                    for (identity, weight, _), source in zip(group, inputs):
                        threshold_metadata = {
                            **identity, **calibration, **source, "protocol": manifest["protocol"],
                            "calibration_inner_fold_ids": inner_ids, "calibration_inputs": inputs,
                            "test_timeline_sha256": test_digest,
                            "threshold_source": parameter_source,
                            "persistence_source": parameter_source,
                            **({"test_array_files": test_timeline["array_files"]} if independent else {}),
                        }
                        path = threshold_dir / (weight.stem + "_threshold.json")
                        path.write_text(json.dumps(threshold_metadata, ensure_ascii=False, indent=2, allow_nan=False),
                                        encoding="utf-8")
                    group_error = None
                except Exception as error:
                    group_error = "{}: {}".format(type(error).__name__, error)
                    print("  calibration unavailable: " + group_error, flush=True)

                # Every inner score and parameter file is ready before any outer score is read.
                for position, (identity, weight, case) in enumerate(group):
                    if group_error is not None:
                        if case["status"] == "pending":
                            case.update(status="calibration_unavailable", error=group_error)
                        continue
                    inference = None
                    try:
                        if file_identity(weight) != inputs[position]["checkpoint"]:
                            raise ValueError("Checkpoint changed after calibration")
                        inference = CheckpointInference(patient_args, weight, model, patient_id, datasets)
                        probability, infer_time = inference.scores(outer_id, test_timeline)
                        prepared = prepare_segments(probability, test_timeline, selected_protocol.moving_average_length)
                        result = evaluate_prepared_segments(prepared, test_timeline, threshold, selected_protocol)
                        metrics = checkpoint_metrics(probability, test_timeline["interictal_count"])
                        row = checkpoint_row(identity, weight, threshold, result, metrics, selected_protocol, infer_time)
                        row.update({key: value for key, value in calibration.items()
                                    if key not in ("validation_fold_metrics", "calibration_stress")})
                        row["calibration_inner_fold_ids"] = json.dumps(inner_ids)
                        if independent:
                            row["interictal_alarm_clock"] = INTERICTAL_CLOCK
                        peak = max((float(scores.max()) for segment, scores in prepared
                                    if segment["phase"] == "preictal"), default=float("nan"))
                        row["preictal_peak_smoothed_probability"] = peak
                        row["missed_below_threshold_grid_floor"] = bool(
                            result["missed_seizures"] and peak <= min(THRESHOLD_ORDER)
                        )
                        row["protocol_version"] = manifest["protocol"]["protocol_version"]
                        details.append(row)
                        for event_id, event in enumerate(result["alarms"]):
                            events.append({**identity, "event_id": event_id, **event})
                        case["status"] = "complete"
                        print("  threshold {:.3f}, persistence {}s, true {}, false {}, hours {:.6f}, FPR/h {:.6f}, lead {}".format(
                            threshold, selection.persistence_second, result["true_alarm_count"], result["false_alarm_count"],
                            result["interictal_duration_hour"], result["fpr_h"], result["prediction_lead_time_sec"]
                        ), flush=True)
                        if save_plots:
                            plots_dir = output / "plots" / requested_model / str(patient_id)
                            try:
                                from EEG_eval.result_plots import save_checkpoint_plots
                                save_checkpoint_plots(
                                    plots_dir, identity, probability, prepared, threshold, result["alarms"],
                                    selected_protocol.persistence_sec,
                                )
                            except Exception as error:
                                print("  Plot export failed for {} in {}: {}: {}".format(
                                    weight.stem, plots_dir, type(error).__name__, error
                                ), file=sys.stderr, flush=True)
                    except Exception as error:
                        case.update(status="error", error="{}: {}".format(type(error).__name__, error))
                        print("  error: " + case["error"], flush=True)
                    finally:
                        if inference is not None:
                            inference.close()
                coverage.extend(case for _, _, case in group)
                write_csv(output / "checkpoint_details.csv", details, coverage[0].keys())
                write_csv(output / "alarm_events.csv", events, (*coverage[0].keys(), "classification", "time_sec"))
                write_csv(output / "coverage.csv", coverage)
                status_path.write_text(json.dumps({
                    "status": "running", "expected_cases": total,
                    "processed_cases": len(coverage),
                    "completed_cases": sum(item["status"] == "complete" for item in coverage),
                }), encoding="utf-8")
                fold_rows, patient_rows, cohort_rows = make_summaries(args, coverage, details, models, patient_ids, input_inventory)
                write_csv(output / "outer_fold_summary.csv", fold_rows)
                write_csv(output / "patient_summary.csv", patient_rows)
                write_csv(output / "cohort_summary.csv", cohort_rows)
            datasets.clear()
    counts = {status: sum(row["status"] == status for row in coverage) for status in sorted({row["status"] for row in coverage})}
    incomplete = any(row["status"] != "complete" for row in coverage)
    status_path.write_text(json.dumps({
        "status": "incomplete" if incomplete else "complete",
        "expected_cases": total, "processed_cases": len(coverage),
        "coverage_status_counts": counts,
    }, indent=2), encoding="utf-8")
    print("Run output: {} | coverage {}".format(output.resolve(), counts), flush=True)
    return int(incomplete)
