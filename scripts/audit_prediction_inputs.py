"""Read-only inventory of prediction folds, data, thresholds, and time metadata.

This audit never loads model weights or changes EEG arrays. A file's row order
is not accepted as evidence of chronology when source timestamps are missing.
"""

import argparse
import ast
import json
from pathlib import Path
import struct
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from EEG_eval.prediction_protocol import DEFAULT_MODELS, SUPPORTED_MODELS, canonical_model_name, model_display_name

CHANNELS = {1: 82, 2: 102, 3: 112, 4: 134, 5: 168, 6: 191}


def read_npy_header(path):
    """Inspect an NPY array without reading its potentially large payload."""
    with path.open("rb") as stream:
        if stream.read(6) != b"\x93NUMPY":
            raise ValueError("Not an NPY file: {}".format(path))
        version = tuple(stream.read(2))
        if version == (1, 0):
            header_length = struct.unpack("<H", stream.read(2))[0]
        elif version in {(2, 0), (3, 0)}:
            header_length = struct.unpack("<I", stream.read(4))[0]
        else:
            raise ValueError("Unsupported NPY version: {}".format(version))
        encoding = "utf-8" if version == (3, 0) else "latin1"
        header = ast.literal_eval(stream.read(header_length).decode(encoding))
    return {"shape": list(header["shape"]), "dtype": header["descr"]}


def read_dataset_configuration(dataset):
    """Read the three configuration functions without importing model packages."""
    config_path = PROJECT_ROOT / "EEG_utils" / "eeg_utils.py"
    tree = ast.parse(config_path.read_text(encoding="utf-8"))
    selected_names = {"GetPatientList", "GetSeizureList", "GetDataPath"}
    functions = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in selected_names
    ]
    scope = {"__file__": str(config_path)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(config_path), "exec"), scope)
    return (
        scope["GetPatientList"](dataset),
        scope["GetSeizureList"](dataset),
        Path(scope["GetDataPath"](dataset)),
    )


def audit_inputs(args):
    patient_names, patient_folds, configured_root = read_dataset_configuration(args.dataset)
    data_root = Path(args.data_root) if args.data_root else configured_root
    result = {
        "dataset": args.dataset,
        "models": args.models,
        "patient_ids": args.patient_ids,
        "data_root": str(data_root),
        "target_preictal_interval_min": args.target_preictal_interval,
        "step_sec": args.step,
        "note": "A chronology status of unverified must not be treated as continuous test data.",
        "patients": [],
        "folds": [],
    }
    for patient_id in args.patient_ids:
        key = str(patient_id)
        if key not in patient_folds:
            raise ValueError("Unknown patient {} for {}".format(patient_id, args.dataset))
        channel_count = CHANNELS[patient_id] if args.dataset == "HH" else args.channels
        base = data_root / patient_names[key] / "{}min_{}step_{}ch".format(
            args.target_preictal_interval, args.step, channel_count
        )
        active_profile = None
        checkpoint_root = Path(args.checkpoint_root)
        if args.dataset == "HH":
            from EEG_eval.data_configuration import hh_experiment_root, data_folder_name
            candidate = hh_experiment_root(PROJECT_ROOT, 300, args.target_preictal_interval * 60, [patient_id])
            historical = PROJECT_ROOT / "experiments/HH_sph300_sop900"
            if candidate != historical and (candidate / "folds.json").is_file():
                active_profile = candidate
                base = data_root / patient_names[key] / data_folder_name(
                    args.target_preictal_interval, args.step, channel_count, 300)
                if checkpoint_root.resolve() == PROJECT_ROOT.resolve():
                    checkpoint_root = candidate
        metadata = sorted({
            str(path) for pattern in ("*timeline*", "*metadata*.json", "*manifest*.json", "*timestamp*")
            for path in base.glob(pattern) if path.is_file()
        })
        requested_timeline_root = getattr(args, "timeline_root", None)
        timeline_root = Path(requested_timeline_root) if requested_timeline_root else (
            active_profile / "timelines" if active_profile is not None
            else PROJECT_ROOT / "evaluation/timelines_annotated")
        restored_timelines = sorted(
            str(path) for path in (timeline_root / args.dataset / "patient{}".format(patient_id)).glob("fold*.json")
        )
        metadata = sorted(set(metadata + restored_timelines))
        chronology_status = "requires_metadata_validation" if metadata else "unverified_no_time_metadata"
        validation_errors = []
        if active_profile is not None:
            from EEG_eval.prediction_protocol import load_timeline
            for path in restored_timelines:
                try:
                    load_timeline(path)
                except (ValueError, OSError) as error:
                    validation_errors.append("{}: {}".format(path, error))
            if len(restored_timelines) == len(patient_folds[key]) and not validation_errors:
                chronology_status = "verified"
            else:
                chronology_status = "incomplete_or_invalid"
        result["patients"].append({
            "patient_id": patient_id,
            "data_directory": str(base),
            "data_directory_exists": base.is_dir(),
            "expected_outer_fold_count": len(patient_folds[key]),
            "time_metadata_candidates": metadata,
            "restored_timeline_file_count": len(restored_timelines),
            "chronology_status": chronology_status,
            "active_experiment_root": str(active_profile) if active_profile is not None else None,
            "timeline_validation_errors": validation_errors,
        })
        for model in args.models:
            checkpoint_model = canonical_model_name(model)
            model_directory = checkpoint_root / "model" / args.dataset / checkpoint_model / key
            for test_id in patient_folds[key]:
                arrays = {}
                missing_data = []
                for phase in ("interictal", "preictal", "ictal"):
                    array_path = base / "{}{}.npy".format(phase, test_id)
                    if active_profile is not None:
                        from EEG_dataset.array_paths import raw_array_path
                        array_path = raw_array_path(base, phase, test_id)
                    if array_path.is_file():
                        arrays[phase] = read_npy_header(array_path)
                    else:
                        missing_data.append(str(array_path))
                    stft_names = (
                        "{}_stft{}.npy".format(phase, test_id),
                        "{}{}_stft.npy".format(phase, test_id),
                        "stft_{}{}.npy".format(phase, test_id),
                        "stft_{}_{}.npy".format(phase, test_id),
                        "{}_{}_stft.npy".format(phase, test_id),
                    )
                    if not args.without_stft:
                        if active_profile is not None:
                            from EEG_dataset.array_paths import stft_array_path
                            try:
                                stft_array_path(base, phase, test_id)
                            except (ValueError, OSError) as error:
                                missing_data.append("STFT for {}{}: {}".format(phase, test_id, error))
                        elif not any((base / name).is_file() for name in stft_names):
                            missing_data.append("STFT for {}{}".format(phase, test_id))
                checkpoints = []
                for val_id in patient_folds[key]:
                    if val_id == test_id:
                        continue
                    weight = model_directory / "patient{}_test{}_val{}.pth".format(patient_id, test_id, val_id)
                    threshold = weight.with_name(weight.stem + "_threshold.json")
                    checkpoint = {
                        "inner_val_id": val_id,
                        "checkpoint_path": str(weight),
                        "checkpoint_exists": weight.is_file(),
                        "threshold_path": str(threshold),
                        "threshold_exists": threshold.is_file(),
                    }
                    if threshold.is_file():
                        checkpoint["threshold_metadata"] = json.loads(threshold.read_text(encoding="utf-8"))
                    checkpoints.append(checkpoint)
                result["folds"].append({
                    "model": model,
                    "patient_id": patient_id,
                    "outer_test_id": test_id,
                    "legacy_checkpoint_path": str(model_directory / "patient{}_{}.pth".format(patient_id, test_id)),
                    "legacy_checkpoint_exists": (model_directory / "patient{}_{}.pth".format(patient_id, test_id)).is_file(),
                    "arrays": arrays,
                    "missing_data": missing_data,
                    "checkpoints": checkpoints,
                })
    checkpoints = [checkpoint for fold in result["folds"] for checkpoint in fold["checkpoints"]]
    result["summary"] = {
        "outer_folds": len({(fold["patient_id"], fold["outer_test_id"]) for fold in result["folds"]}),
        "model_outer_fold_pairs": len(result["folds"]),
        "legacy_single_split_checkpoints": sum(fold["legacy_checkpoint_exists"] for fold in result["folds"]),
        "expected_nested_checkpoints": len(checkpoints),
        "missing_checkpoints": sum(not checkpoint["checkpoint_exists"] for checkpoint in checkpoints),
        "missing_thresholds": sum(not checkpoint["threshold_exists"] for checkpoint in checkpoints),
        "folds_with_missing_data": sum(bool(fold["missing_data"]) for fold in result["folds"]),
        "patients_without_time_metadata": sum(not patient["time_metadata_candidates"] for patient in result["patients"]),
        "restored_timeline_files": sum(patient["restored_timeline_file_count"] for patient in result["patients"]),
        "threshold_note": "Original threshold sidecars only; corrected thresholds are written inside each evaluation run.",
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HH", choices=("HH", "CHB"))
    parser.add_argument("--patient-ids", type=int, nargs="+", default=None)
    parser.add_argument("--models", nargs="+", type=model_display_name, choices=SUPPORTED_MODELS, default=list(DEFAULT_MODELS))
    parser.add_argument("--checkpoint-root", default=str(PROJECT_ROOT))
    parser.add_argument("--data-root")
    parser.add_argument("--timeline-root", default=None)
    parser.add_argument("--target-preictal-interval", type=int, default=15)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--channels", type=int, default=18, help="Channel count for CHB data")
    parser.add_argument("--without-stft", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.patient_ids is None:
        args.patient_ids = ([1, 2, 3, 4, 5, 6] if args.dataset == "HH"
                            else [int(key) for key in read_dataset_configuration("CHB")[0]])
    result = audit_inputs(args)
    if args.output:
        # Use exclusive creation so a previous audit can never be overwritten.
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        print("Audit report: {}".format(args.output))
        print(json.dumps(result["summary"], ensure_ascii=False))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
