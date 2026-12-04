"""Bind prediction data, folds and paths to an explicit SPH/SOP definition."""

import copy
import json
import math
from pathlib import Path


def seconds_label(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Durations must be finite and nonnegative")
    return "{:g}".format(value).replace(".", "p")


def data_folder_name(preictal_min, step_sec, channels, sph_sec=None):
    name = "{}min_{}step_{}ch".format(preictal_min, step_sec, channels)
    return name if sph_sec is None else name + "_sph{}s".format(seconds_label(sph_sec))


def experiment_name(sph_sec, sop_sec, dataset="CHB"):
    return "{}_sph{}_sop{}".format(dataset, seconds_label(sph_sec), seconds_label(sop_sec))


def hh_experiment_root(project_root, sph_sec, sop_sec, patient_ids=None):
    """Select a verified rebuilt patient profile when one patient is requested."""
    project_root = Path(project_root)
    root = project_root / "experiments" / experiment_name(sph_sec, sop_sec, "HH")
    registry = root / "patient_contexts.json"
    if patient_ids and len(set(patient_ids)) == 1 and registry.is_file():
        contexts = json.loads(registry.read_text(encoding="utf-8"))["patient_contexts"]
        context = contexts.get(str(patient_ids[0]))
        if context is not None:
            selected = Path(context["experiment_root"])
            return selected if selected.is_absolute() else project_root / selected
    return root


def configure_chb_paths(args, project_root):
    if args.dataset_name != "CHB":
        return args
    sop = args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60
    if not math.isclose(sop, args.target_preictal_interval * 60, rel_tol=0, abs_tol=1e-7):
        raise ValueError("SOP must match target_preictal_interval in minutes")
    args.sop_second = sop
    root = Path(project_root) / "experiments" / experiment_name(args.sph_second, sop)
    if args.checkpoint_dir is None:
        args.checkpoint_dir = str(root)
    if args.timeline_root is None:
        args.timeline_root = str(root / "timelines")
    if getattr(args, "fold_manifest", None) is None:
        args.fold_manifest = str(root / "folds.json")
    return args


def configure_hh_paths(args, project_root):
    """Keep newly recut HH data and checkpoints separate from legacy HH runs."""
    if args.dataset_name != "HH":
        return args
    sop = args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60
    if not math.isclose(sop, args.target_preictal_interval * 60, rel_tol=0, abs_tol=1e-7):
        raise ValueError("SOP must match target_preictal_interval in minutes")
    args.sop_second = sop
    args._hh_project_root = str(project_root)
    default_paths = dict(getattr(args, "_hh_default_paths", {}))
    patient_ids = ([args.patient_id] if getattr(args, "patient_id", None) is not None
                   else getattr(args, "patient_ids", None))
    root = hh_experiment_root(project_root, args.sph_second, sop, patient_ids)
    if args.checkpoint_dir is None:
        args.checkpoint_dir = str(root)
        default_paths["checkpoint_dir"] = args.checkpoint_dir
    if args.timeline_root is None:
        args.timeline_root = str(root / "timelines")
        default_paths["timeline_root"] = args.timeline_root
    if getattr(args, "fold_manifest", None) is None:
        args.fold_manifest = str(root / "folds.json")
        default_paths["fold_manifest"] = args.fold_manifest
    args._hh_default_paths = default_paths
    return args


def hh_patient_args(args, patient_id):
    """Resolve a patient's registered inputs while retaining explicit CLI paths."""
    selected = copy.copy(args)
    selected.patient_id = patient_id
    selected.patient_ids = None
    if args.dataset_name == "HH" and hasattr(args, "_hh_project_root"):
        for field, default in args._hh_default_paths.items():
            if getattr(selected, field, None) == default:
                setattr(selected, field, None)
        configure_hh_paths(selected, args._hh_project_root)
    return selected


def configure_prediction_paths(args, project_root):
    return configure_hh_paths(args, project_root) if args.dataset_name == "HH" else configure_chb_paths(args, project_root)


def folds_for_args(args, fallback):
    path = getattr(args, "fold_manifest", None)
    if path is None:
        return fallback
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Prepare the new {} data first; fold manifest is missing: {}".format(args.dataset_name, path))
    manifest = json.loads(path.read_text(encoding="utf-8"))
    sop = args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60
    if (manifest.get("dataset") != args.dataset_name
            or manifest.get("sph_sec") != args.sph_second or manifest.get("sop_sec") != sop):
        raise ValueError("Fold manifest and requested dataset/SPH/SOP differ")
    if manifest.get("status") != "ready":
        raise ValueError("Data preparation is incomplete ({}); resolve the pending data/annotation policy before training/testing".format(
            manifest.get("status")))
    if manifest.get("source_annotation_overrides"):
        from EEG_eval.prediction_protocol import file_identity, resolve_identity
        for source in manifest["source_annotation_overrides"]:
            source = resolve_identity(source)
            if file_identity(source["path"]) != source:
                raise ValueError("Verified source annotation snapshot changed; prepare data again")
    folds = {str(pid): list(ids) for pid, ids in manifest["patient_folds"].items()}
    for pid, ids in folds.items():
        if pid not in fallback or len(ids) != len(set(ids)) or not set(ids).issubset(fallback[pid]):
            raise ValueError("Fold manifest changed the original fold identities")
        if len(ids) < 3:
            raise ValueError("Patient {} has fewer than three usable folds for nested validation".format(pid))
    if args.dataset_name == "HH" and hasattr(args, "_hh_project_root"):
        patient_id = getattr(args, "patient_id", None)
        patients = ([patient_id] if patient_id is not None else
                    (getattr(args, "patient_ids", None) or [int(pid) for pid in folds]))
        for patient in dict.fromkeys(patients):
            selected = hh_patient_args(args, patient)
            if selected.fold_manifest != args.fold_manifest:
                patient_folds = folds_for_args(selected, fallback)
                if str(patient) not in patient_folds:
                    raise ValueError("Registered HH profile has no usable folds for patient {}".format(patient))
                folds[str(patient)] = patient_folds[str(patient)]
    return folds


def validate_dataset_timing(timeline, args):
    if args.dataset_name not in {"CHB", "HH"}:
        return
    definition = timeline.get("preictal_definition")
    sop = args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60
    if not definition or definition.get("sph_sec") != args.sph_second or definition.get("sop_sec") != sop:
        raise ValueError("{} data were not cut with the requested SPH/SOP; prepare new data and timelines".format(args.dataset_name))
    for segment in timeline["segments"]:
        if segment["phase"] != "preictal":
            continue
        onset = segment["seizure_onset_sec"]
        quantized = (args.dataset_name == "HH" and timeline.get("time_quantization", {}).get("method")
                     == "floor_sph_cutoff_to_source_256hz_grid")
        left_tolerance = 1 / 256 + 1e-6 if quantized else 1e-7
        right_tolerance = 1e-6 if quantized else 1e-7
        if any(start < onset - args.sph_second - sop - left_tolerance for start in segment["window_start_sec"]):
            raise ValueError("Preictal input starts outside the requested SPH+SOP interval")
        if any(end > onset - args.sph_second + right_tolerance for end in segment["window_end_sec"]):
            raise ValueError("Preictal input includes the SPH exclusion interval")
