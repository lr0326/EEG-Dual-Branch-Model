"""Verify prepared HH arrays, original negative membership and SPH/SOP clocks."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_dataset.array_paths import raw_array_path, stft_array_path
from EEG_eval.data_configuration import folds_for_args, validate_dataset_timing
from EEG_eval.prediction_protocol import file_identity, json_digest, load_timeline
from scripts.audit_prediction_inputs import CHANNELS, read_dataset_configuration
from scripts.prepare_chb_prediction_data import checked_write_json
from scripts.prepare_hh_prediction_data import policy_inputs


def verify(experiment_root):
    root = Path(experiment_root)
    manifest = json.loads((root / "folds.json").read_text(encoding="utf-8"))
    args = SimpleNamespace(dataset_name="HH", sph_second=manifest["sph_sec"], sop_second=manifest["sop_sec"],
                           fold_manifest=str(root / "folds.json"), experiment_root=root, audit_only=True)
    names, configured, data_root = read_dataset_configuration("HH")
    folds = folds_for_args(args, configured)
    policy, comparison, identity = policy_inputs(args, configured)
    if policy is None:
        raise ValueError("HH data have no confirmed annotation policy")
    audit = json.loads((root / "data_preparation_audit.json").read_text(encoding="utf-8"))
    planned = {(row["patient_id"], row["fold_id"]): row for row in audit["plans"]}
    from EEG_preprocess.offline_stft_precompute import compute_stft_batch_chb_style
    rows, original_sources = [], {}
    for pid_string, ids in folds.items():
        pid = int(pid_string)
        for fold in ids:
            plan = planned[(pid, fold)]
            path = root / "timelines" / "HH" / ("patient{}".format(pid)) / ("fold{}.json".format(fold))
            timeline = load_timeline(path)
            validate_dataset_timing(timeline, args)
            old = load_timeline(plan["legacy_timeline_path"])
            if timeline["interictal_count"] != old["interictal_count"]:
                raise ValueError("HH original negative fold size changed")
            for value in ("interictal",):
                if timeline["array_files"][value] != old["array_files"][value]:
                    raise ValueError("HH original negative array was replaced")
            old_segments = [segment for segment in old["segments"] if segment["phase"] == "interictal"]
            new_segments = [segment for segment in timeline["segments"] if segment["phase"] == "interictal"]
            if old_segments != new_segments:
                raise ValueError("HH original negative row/time membership changed")
            base = Path(timeline["array_files"]["preictal"]["path"]).parent
            raw = np.load(raw_array_path(base, "preictal", fold), mmap_mode="r", allow_pickle=False)
            spectral = np.load(stft_array_path(base, "preictal", fold), mmap_mode="r", allow_pickle=False)
            if raw.shape != (180, 1280, CHANNELS[pid]) or spectral.shape != (180, CHANNELS[pid], 114, 9):
                raise ValueError("HH prepared positive raw/STFT shapes differ from the protocol")
            if raw.dtype != np.float32 or spectral.dtype != np.float32:
                raise ValueError("HH prepared raw and STFT arrays must be float32")
            if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(spectral)):
                raise ValueError("HH prepared arrays contain nonfinite values")
            if float(spectral.min()) < -1e-6 or float(spectral.max()) > 1 + 1e-6:
                raise ValueError("HH STFT normalization is outside [0, 1]")
            probes = [0, 90, 179]
            recomputed = compute_stft_batch_chb_style(np.asarray(raw[probes]).transpose(0, 2, 1), fs=256)
            maximum_difference = float(np.max(np.abs(recomputed - spectral[probes])))
            if not np.allclose(recomputed, spectral[probes], rtol=1e-5, atol=1e-6):
                raise ValueError("HH saved STFT windows do not match their saved raw inputs")
            receipt = json.loads((base / ("prepared_fold{}.json".format(fold))).read_text(encoding="utf-8"))
            if receipt["recipe_sha256"] != json_digest(plan):
                raise ValueError("HH prepared fold does not belong to the current source/label plan")
            if receipt["positive_window_count"] != 180 or receipt["positive_duration_sec"] != 900:
                raise ValueError("HH positive interval is incomplete")
            for generated in receipt["generated_files"]:
                if file_identity(generated["path"]) != generated:
                    raise ValueError("A generated HH file changed after preparation")
            references = json.loads((base / "array_references.json").read_text(encoding="utf-8"))
            for reference in references["files"].values():
                if file_identity(reference["path"]) != reference:
                    raise ValueError("An original HH array/STFT reference changed")
            for phase in ("interictal", "ictal"):
                original = np.load(raw_array_path(base, phase, fold), mmap_mode="r", allow_pickle=False)
                original_stft = np.load(stft_array_path(base, phase, fold), mmap_mode="r", allow_pickle=False)
                if len(original_stft) != len(original):
                    raise ValueError("HH original raw/STFT row counts differ")
                if phase == "interictal" and len(original) != timeline["interictal_count"]:
                    raise ValueError("HH negative timeline and arrays have different row counts")
                del original, original_stft
            windows = sorted([(index, start, end) for segment in timeline["segments"] if segment["phase"] == "preictal"
                              for index, start, end in zip(segment["sample_indices"], segment["window_start_sec"], segment["window_end_sec"])])
            starts, ends = np.array([row[1] for row in windows]), np.array([row[2] for row in windows])
            if not np.allclose(ends - starts, 5) or not np.allclose(np.diff(starts), 5):
                raise ValueError("HH positive inputs have a duplicated or missing physical interval")
            if policy["onset_policy"] == "legacy_table":
                if not np.allclose(starts, -1200 + np.arange(180) * 5, rtol=0, atol=1e-7):
                    raise ValueError("HH inputs are not exactly 20-5 minutes before their preserved manual onset")
                if timeline["verification"]["preictal_annotation"]["annotated_onset_sec_in_source"] != plan["manual_onset_sec"]:
                    raise ValueError("HH manual seizure onset changed")
            if timeline["additional_source_events"] != plan["additional_source_events"]:
                raise ValueError("The retained HH EDF annotations disappeared from the timeline")
            clock = json.loads(Path(plan["source_clock_identity"]["path"]).read_text(encoding="utf-8"))
            for source in clock["recipe"]["records"]:
                original_sources[source["path"]] = source
            row = {"patient_id": pid, "fold_id": fold, "positive_window_count": 180,
                   "positive_duration_sec": 900, "interictal_window_count": timeline["interictal_count"],
                   "interictal_duration_hour": timeline["interictal_count"] * 5 / 3600,
                   "first_input_start_relative_sec": float(starts[0]), "last_input_end_relative_sec": float(ends[-1]),
                   "annotated_onset_sec": plan["annotated_onset_sec"],
                   "retained_additional_events": len(plan["additional_source_events"]),
                   "stft_recompute_maximum_difference": maximum_difference,
                   "minimum_waveform_probe_correlation": min(check["median_channel_correlation"] for check in
                       timeline["verification"]["preictal_annotation"]["raw_waveform_checks"])}
            rows.append(row)
            print("verified patient {} fold {}: 180 windows, 900s; STFT difference {:.3g}".format(pid, fold, maximum_difference), flush=True)
            del raw, spectral, recomputed
    if any(file_identity(source["path"]) != source for source in original_sources.values()):
        raise ValueError("HH original EDF sources changed")
    return {"status": "verified", "dataset": "HH", "sph_sec": 300, "sop_sec": 900,
            "patient_count": len(folds), "outer_fold_count": len(rows),
            "nested_checkpoints_per_model": sum(len(ids) * (len(ids) - 1) for ids in folds.values()),
            "positive_window_count": len(rows) * 180, "positive_duration_sec": len(rows) * 900,
            "original_source_edf_count": len(original_sources), "training_started": False,
            "annotation_policy": manifest["annotation_policy"], "retained_annotated_folds": manifest["retained_annotated_folds"],
            "fold_manifest_identity": file_identity(root / "folds.json"), "folds": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", type=Path, default=ROOT / "experiments" / "HH_sph300_sop900")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify(args.experiment_root)
    output = args.output or args.experiment_root / "data_verification.json"
    checked_write_json(output, report)
    print("HH data verified: {} patients, {} outer folds, {} nested checkpoints/model".format(
        report["patient_count"], report["outer_fold_count"], report["nested_checkpoints_per_model"]), flush=True)


if __name__ == "__main__":
    main()
