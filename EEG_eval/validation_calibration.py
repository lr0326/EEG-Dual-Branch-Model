"""Training-time calibration shared by HH and CHB nested validation."""

from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch

from EEG_eval.data_configuration import validate_dataset_timing
from EEG_eval.joint_calibration import joint_protocol_metadata, select_validation_alarm_parameters
from EEG_eval.ordered_interictal import with_ordered_interictal, with_ordered_stft
from EEG_eval.prediction_protocol import (
    DUAL_BRANCH_MODELS, PredictionProtocol, evaluate_prediction, load_timeline, validate_timeline,
)


def _prediction_protocol(args):
    sop = args.sop_second if args.sop_second is not None else args.target_preictal_interval * 60
    refractory = args.refractory_second if args.refractory_second is not None else args.sph_second + sop
    return PredictionProtocol(
        moving_average_length=args.moving_average_length,
        sph_sec=args.sph_second, sop_sec=sop, refractory_sec=refractory,
        max_fpr_per_hour=args.max_fpr_per_hour,
    )


def training_checkpoint_protocol(args, model_name=None):
    protocol = _prediction_protocol(args)
    if model_name in DUAL_BRANCH_MODELS:
        return {
            "protocol_version": "train-accuracy-patience-v1",
            "interictal_source": "val_interictal",
            "early_stopping_monitor": "max_train_accuracy",
            "early_stopping_patience": getattr(args, "early_stop_patience", 15),
            "checkpoint_selection": "min_inner_balanced_bce_in_stalled_epochs",
            "fallback_checkpoint_selection": "max_inner_window_roc_auc_then_min_inner_balanced_bce",
            "tie_break": "earliest_epoch",
            "alarm_calibration": "pooled_inner_validation_at_test",
            "sph_sec": protocol.sph_sec,
            "sop_sec": protocol.sop_sec,
        }
    return {**joint_protocol_metadata(protocol, scope="single_inner_fold"),
            "interictal_source": "val_interictal"}


def _validation_timeline(val_set, args):
    root = getattr(args, "timeline_root", os.path.join(
        str(Path(__file__).resolve().parents[1]), "evaluation", "timelines_annotated"
    ))
    path = Path(root) / args.dataset_name / "patient{}".format(args.patient_id) / "fold{}.json".format(val_set.seizure_id)
    if getattr(val_set, "interictal_source", "legacy") == "val_interictal":
        timeline = load_timeline(path, verify_phases={"preictal"})
        preictal_path = Path(timeline["array_files"]["preictal"]["path"])
        expected_path = val_set.array_base / f"preictal{val_set.seizure_id}.npy"
        if preictal_path.resolve() != expected_path.resolve():
            raise ValueError(f"Validation timeline uses {preictal_path}; expected {expected_path}")
        timeline = with_ordered_interictal(timeline)
        if val_set.use_offline_stft:
            timeline = with_ordered_stft(timeline)
        validate_timeline(timeline, val_set.interictal_length, val_set.preictal_length)
    else:
        timeline = load_timeline(path, val_set.interictal_length, val_set.preictal_length)
    validate_dataset_timing(timeline, args)
    if timeline["dataset"] != args.dataset_name:
        raise ValueError("Validation timeline belongs to a different dataset")
    if timeline["patient_id"] != args.patient_id or timeline["outer_fold_id"] != val_set.seizure_id:
        raise ValueError("Validation timeline belongs to a different patient or fold")
    if timeline["step_sec"] != args.step_preictal:
        raise ValueError("Validation timeline sampling step does not match training")
    return timeline


def _validation_alarm_metrics(probability, val_set, threshold, args, sop_second, refractory_second):
    """Raw probabilities are smoothed separately inside each verified segment."""
    protocol = replace(_prediction_protocol(args), persistence_sec=args.persistence_second)
    result = evaluate_prediction(probability, _validation_timeline(val_set, args), threshold, protocol)
    return result["seizure_sensitivity"], result["fpr_h"]


def _select_validation_threshold(probability, val_set, args):
    protocol = _prediction_protocol(args)
    selection = select_validation_alarm_parameters(
        probability, _validation_timeline(val_set, args), protocol
    )
    metrics = {
        **selection.metadata(),
        "sensitivity": selection.sensitivity,
        "fpr_per_hour": selection.fpr_per_hour,
    }
    return selection.threshold, metrics, protocol.sop_sec, protocol.refractory_sec


def require_matching_training_calibration(checkpoint_path, expected_protocol):
    checkpoint = Path(checkpoint_path)
    metadata_path = checkpoint.with_name(checkpoint.stem + "_threshold.json")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot verify the training protocol for {checkpoint}; use a new --checkpoint_dir") from error
    if metadata.get("protocol") != expected_protocol:
        raise ValueError(f"Checkpoint {checkpoint} uses a different training protocol; use a new --checkpoint_dir")


def _calibrate_validation_threshold(model, trainer, val_loader, val_set, args):
    from EEG_eval.revision_inference import positive_probabilities
    if not isinstance(val_loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("Alarm calibration requires an unshuffled validation loader")
    was_training = model.training
    model.eval()
    score_chunks = []
    try:
        with torch.no_grad():
            for data, target in val_loader:
                data, target = trainer._move_to_device(data, target)
                data = trainer._prepare_input(data)
                output, _ = trainer._forward_output(data)
                score_chunks.append(positive_probabilities(output, int(target.shape[0])))
    finally:
        model.train(was_training)
    if not score_chunks:
        raise RuntimeError("Validation loader returned no samples; cannot determine threshold")
    probability = np.concatenate(score_chunks, axis=0)
    return _select_validation_threshold(probability, val_set, args)
