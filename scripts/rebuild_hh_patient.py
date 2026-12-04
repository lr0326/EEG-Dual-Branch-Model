"""Rebuild one updated HH patient's source audit, chronology and SPH/SOP inputs.

Existing raw NPY membership is preserved. A separate experiment profile keeps
the updated patient independent of historical patients and model checkpoints.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_eval.prediction_protocol import file_identity
from scripts.audit_prediction_inputs import CHANNELS, read_dataset_configuration
from scripts.prepare_chb_prediction_data import checked_write_json, replace_json


def reference_stft(base, fold_ids, channels):
    """Write bounded-size STFT batches and bind each result to its raw array."""
    from EEG_preprocess.offline_stft_precompute import compute_stft_batch_chb_style, ensure_bct

    for fold in fold_ids:
        for phase in ("interictal", "ictal"):
            source = base / ("{}{}.npy".format(phase, fold))
            destination = base / ("{}_stft{}.npy".format(phase, fold))
            receipt_path = destination.with_suffix(".source.json")
            identity = file_identity(source)
            raw = np.load(source, mmap_mode="r", allow_pickle=False)
            if raw.ndim != 3 or channels not in raw.shape[1:]:
                raise ValueError("HH raw input has an unexpected channel layout: {}".format(source))
            expected_shape = (len(raw), channels, 114, 9)
            if destination.is_file():
                saved = np.load(destination, mmap_mode="r", allow_pickle=False)
                if saved.shape != expected_shape or saved.dtype != np.float32:
                    raise ValueError("Existing HH STFT has a different layout")
                probes = sorted({0, len(raw) // 2, len(raw) - 1}) if len(raw) else []
                if probes:
                    reference = compute_stft_batch_chb_style(ensure_bct(np.asarray(raw[probes])), fs=256)
                    if not np.allclose(reference, saved[probes], rtol=1e-5, atol=1e-6):
                        raise ValueError("Existing HH STFT does not match its raw source")
                del saved
            else:
                with tempfile.NamedTemporaryFile(prefix="stft_pending_", suffix=".npy", dir=base, delete=False) as stream:
                    temporary = Path(stream.name)
                try:
                    saved = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=expected_shape)
                    for left in range(0, len(raw), 32):
                        right = min(len(raw), left + 32)
                        values = compute_stft_batch_chb_style(ensure_bct(np.asarray(raw[left:right])), fs=256)
                        if not np.all(np.isfinite(values)):
                            raise ValueError("HH STFT contains nonfinite values")
                        saved[left:right] = values
                    saved.flush()
                    del saved
                    temporary.rename(destination)
                finally:
                    if temporary.exists():
                        temporary.unlink()
            receipt = {"source": identity, "array": file_identity(destination),
                       "pipeline": "chb_style", "sample_rate_hz": 256, "n_fft": 256, "noverlap": 128}
            checked_write_json(receipt_path, receipt)
            del raw
            print("verified STFT {} fold {}: {}".format(phase, fold, expected_shape), flush=True)


def publish_profile(profile, patient_id, report_path):
    """Point single-patient train/test/preprocess commands at the verified profile."""
    registry_path = ROOT / "experiments/HH_sph300_sop900/patient_contexts.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {
        "version": 1, "patient_contexts": {},
    }
    try:
        location = profile.relative_to(ROOT).as_posix()
    except ValueError:
        location = str(profile)
    registry["patient_contexts"][str(patient_id)] = {
        "experiment_root": location, "verification_report": file_identity(report_path),
    }
    if not registry_path.is_file() or json.loads(registry_path.read_text(encoding="utf-8")) != registry:
        replace_json(registry_path, registry)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient_id", type=int, default=1)
    parser.add_argument("--experiment_root", type=Path)
    args = parser.parse_args(argv)
    patient_id = args.patient_id
    names, folds, data_root = read_dataset_configuration("HH")
    fold_ids = folds[str(patient_id)]
    channels = CHANNELS[patient_id]
    base = data_root / names[str(patient_id)] / ("15min_5step_{}ch".format(channels))
    profile = (args.experiment_root or ROOT / "experiments" / (
        "HH_sph300_sop900_patient{}_{}ch_{}fold".format(patient_id, channels, len(fold_ids)))).resolve()
    legacy_root = profile / "legacy_timelines"
    profile.mkdir(parents=True, exist_ok=True)
    from scripts.recover_prediction_timeline import annotation_candidates, recover_patient
    source, annotations = annotation_candidates(patient_id, len(fold_ids), "HH")[0]
    source_identity = file_identity(source)
    settings = {"dataset": "HH", "patient_ids": [patient_id], "channels": channels,
                "source_fold_ids": fold_ids, "sph_sec": 300, "sop_sec": 900,
                "legacy_timeline_root": str(legacy_root), "manual_annotation_source": source_identity,
                "negative_arrays": [file_identity(base / ("interictal{}.npy".format(fold))) for fold in fold_ids]}
    checked_write_json(profile / "preparation_settings.json", settings)

    print("Recovering source chronology for patient {}...".format(patient_id), flush=True)
    recovery_args = SimpleNamespace(
        dataset="HH", data_root=str(data_root), preictal_min=15, step_sec=5, sample_rate=256,
        output_root=str(legacy_root), seeds=[19980702, 20250830, 20221110],
        allow_source_subset=True, interictal_only=True,
    )
    recovery = recover_patient(recovery_args, patient_id)
    checked_write_json(profile / "source_chronology_verification.json", recovery)

    print("Auditing current EDF annotations...", flush=True)
    from scripts.audit_hh_source_annotations import main as audit_main
    audit_main(["--patient_ids", str(patient_id), "--experiment_root", str(profile),
                "--legacy_timeline_root", str(legacy_root), "--quiet"])
    comparison_path = profile / "source_annotation_comparison.json"
    policy_path = profile / "data_policy.json"
    if not policy_path.is_file():
        previous_policy_path = ROOT / "experiments/HH_sph300_sop900/data_policy.json"
        previous = json.loads(previous_policy_path.read_text(encoding="utf-8"))
        if previous.get("confirmed") is not True:
            raise ValueError("The current HH source/onset policy has not been confirmed")
        policy = {
            "version": 1, "dataset": "HH", "confirmed": True,
            "onset_policy": previous["onset_policy"],
            "additional_event_policy": previous["additional_event_policy"],
            "annotation_comparison_identity": file_identity(comparison_path),
            "manual_annotation_source": source_identity,
            "inherited_policy": file_identity(previous_policy_path),
            "rebuild_requested_by": "user", "rebuilt_at": datetime.now(timezone.utc).isoformat(),
            "instruction": "Rebuild the updated patient using the supplied manual table; retain the already confirmed HH source/onset policy.",
        }
        checked_write_json(policy_path, policy)

    reference_stft(base, fold_ids, channels)
    from scripts.prepare_hh_prediction_data import main as prepare_main
    print("Preparing SPH=300s / SOP=900s inputs...", flush=True)
    prepare_main(["--patient_ids", str(patient_id), "--experiment_root", str(profile),
                  "--legacy_timeline_root", str(legacy_root),
                  "--short_record_policy", "complete", "--cluster_policy", "first"])
    from scripts.verify_hh_preparation import verify
    report = verify(profile)
    if report["outer_fold_count"] != len(fold_ids):
        raise ValueError("The updated patient's complete source folds were not all prepared")
    if any(file_identity(identity["path"]) != identity for identity in settings["negative_arrays"]):
        raise ValueError("Original interictal array membership changed during the rebuild")
    report_path = profile / "data_verification.json"
    checked_write_json(report_path, report)
    publish_profile(profile, patient_id, report_path)
    print("Ready: patient {}, {} channels, {} folds, {} nested checkpoints per model".format(
        patient_id, channels, report["outer_fold_count"], report["nested_checkpoints_per_model"]), flush=True)
    print("Verified experiment profile: {}".format(profile), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
