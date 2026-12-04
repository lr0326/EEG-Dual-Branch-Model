"""Complete CHB16 fold8 and revise the untrained SPH300/SOP900 experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_eval.prediction_protocol import DEFAULT_MODELS, file_identity, json_digest, load_timeline
from scripts.audit_chb_preictal_coverage import parse_binary_seizures, parse_summary
from scripts.audit_prediction_inputs import read_dataset_configuration, read_npy_header
from scripts.prepare_chb_prediction_data import (
    begin_ready_amendment, checked_write_json, main as prepare_data,
    replace_json, verify_positive_pieces, window_pieces,
)
from scripts.recover_prediction_timeline import recover_patient


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def source_snapshot(patient_dir, data_root):
    import mne

    summary = patient_dir / "chb16-summary.txt"
    entries = parse_summary(summary.read_text(encoding="utf-8"))
    sources = {str(summary): file_identity(summary)}
    events = []
    for name, annotation in entries.items():
        if not annotation["seizures"]:
            continue
        source = patient_dir / name
        binary = patient_dir / (name + ".seizures")
        pairs = parse_binary_seizures(binary.read_bytes())
        if pairs != [tuple(pair) for pair in annotation["seizures"]]:
            raise ValueError("CHB16 summary and binary annotations disagree: " + name)
        sources[str(source)] = file_identity(source)
        sources[str(binary)] = file_identity(binary)
        with mne.io.read_raw_edf(str(source), preload=False, verbose="ERROR") as raw:
            start = raw.info["meas_date"].timestamp()
            duration = raw.n_times / float(raw.info["sfreq"])
        for index, (onset, end) in enumerate(pairs, 1):
            if not 0 <= onset < end <= duration:
                raise ValueError("Annotation outside CHB16 EDF")
            events.append({"source_file": str(source.resolve()), "file_seizure_number": index,
                           "onset_sec_in_source": onset, "end_sec_in_source": end,
                           "onset_epoch": start + onset, "end_epoch": start + end})
    if len(events) != 10:
        raise ValueError("Expected all 10 original CHB16 seizures")
    canonical = patient_dir / "chb16_18.edf"
    local = data_root / "chb16" / "seizure" / "9.edf"
    canonical_sha, local_sha = sha256(canonical), sha256(local)
    if canonical_sha != local_sha:
        raise ValueError("Project fold8 source is not the supplied original chb16_18.edf")
    return {
        "version": 1, "dataset": "CHB", "patient_id": 16, "verified": True,
        "verification": "all summary onset/offset pairs matched binary seizure markers",
        "source_files": list(sources.values()), "events": sorted(events, key=lambda row: row["onset_epoch"]),
        "fold8_original_source": file_identity(canonical), "fold8_project_source": file_identity(local),
        "fold8_source_sha256": canonical_sha, "fold8_annotated_onset_sec": 1909,
        "fold8_target_interval_in_source_sec": [709, 1609],
    }


def recover_fold8(data_root, work_root):
    args = SimpleNamespace(dataset="CHB", data_root=str(data_root), channels=18,
                           preictal_min=15, step_sec=5, sample_rate=256,
                           seeds=[19980702, 20250830, 20221110], output_root=str(work_root / "legacy_timelines"))
    recovery = recover_patient(args, 16)
    if recovery["selected_fold_ids"] != list(range(9)):
        raise ValueError("All nine original source partitions must be considered")
    staging = Path(args.output_root) / "CHB" / "patient16"
    original = ROOT / "evaluation" / "timelines_annotated" / "CHB" / "patient16"
    # Membership and source clock must reproduce the eight earlier timelines;
    # diagnostic candidate lists can differ when recovering just this patient.
    for fold in range(8):
        old, recovered = load_timeline(original / ("fold{}.json".format(fold))), load_timeline(staging / ("fold{}.json".format(fold)))
        for key in ("array_files", "interictal_count", "preictal_count", "segments"):
            if old[key] != recovered[key]:
                raise ValueError("Recovered existing fold membership changed: fold{} {}".format(fold, key))
    fold8 = load_timeline(staging / "fold8.json")
    checked_write_json(original / "fold8.json", fold8)
    return recovery


def verify_ready(experiment_root, data_root, snapshot):
    import mne
    from EEG_dataset.array_paths import raw_array_path, stft_array_path
    from EEG_eval.data_configuration import validate_dataset_timing
    from scripts.recover_prediction_timeline import annotation_candidates

    manifest = json.loads((experiment_root / "folds.json").read_text(encoding="utf-8"))
    if manifest["status"] != "ready" or manifest["patient_folds"]["16"] != [0, 2, 3, 4, 5, 8]:
        raise ValueError("Corrected patient16 split is not active")
    if len(manifest["patient_folds"]) != 18 or sum(map(len, manifest["patient_folds"].values())) != 80:
        raise ValueError("Expected 18 eligible patients and 80 outer folds")
    audit = json.loads((experiment_root / "data_preparation_audit.json").read_text(encoding="utf-8"))
    by_fold = {(plan["patient_id"], plan["fold_id"]): plan for plan in audit["plans"]}
    checks = []
    args = SimpleNamespace(dataset_name="CHB", sph_second=300, sop_second=900)
    for patient, ids in manifest["patient_folds"].items():
        for fold in ids:
            pid = int(patient)
            base = data_root / ("chb{:02d}".format(pid)) / "15min_5step_18ch_sph300s"
            timeline = load_timeline(experiment_root / "timelines" / "CHB" / ("patient{}".format(pid)) / ("fold{}.json".format(fold)))
            validate_dataset_timing(timeline, args)
            plan = by_fold[(pid, fold)]
            if not plan["complete_interval"] or plan["available_window_count"] != 180 or plan["rejected_ictal_windows"]:
                raise ValueError("Incomplete or ictal-contaminated selected fold")
            for phase in ("preictal", "interictal", "ictal"):
                raw, stft = raw_array_path(base, phase, fold), stft_array_path(base, phase, fold)
                raw_info, stft_info = read_npy_header(raw), read_npy_header(stft)
                if raw_info["shape"][0] != stft_info["shape"][0]:
                    raise ValueError("Raw/STFT membership differs")
                if phase == "preictal" and (raw_info["shape"] != [180, 1280, 18]
                                             or stft_info["shape"] != [180, 18, 114, 9]):
                    raise ValueError("Unexpected new positive tensor shape")
            receipt = json.loads((base / ("prepared_fold{}.json".format(fold))).read_text(encoding="utf-8"))
            if receipt["recipe_sha256"] != json_digest(plan):
                raise ValueError("Selected data receipt differs from the active source plan")
            if any(file_identity(item["path"]) != item for item in receipt["generated_files"]):
                raise ValueError("Selected prepared array or timeline changed")
            checks.append({"patient_id": pid, "fold_id": fold, "preictal_windows": 180,
                           "interictal_windows": timeline["interictal_count"]})
    new_array = np.load(data_root / "chb16/15min_5step_18ch_sph300s/preictal8.npy", mmap_mode="r")
    plan8 = by_fold[(16, 8)]
    canonical_plan = [{**window, "source_file": snapshot["fold8_original_source"]["path"]} for window in plan8["windows"]]
    original_checks = verify_positive_pieces(new_array, window_pieces(canonical_plan, 5), 256)
    return {"selected_fold_checks": checks, "fold8_original_edf_waveform_checks": original_checks,
            "patient16_folds": manifest["patient_folds"]["16"], "eligible_patient_count": 18,
            "outer_fold_count": 80, "prepared_qualified_positive_count": audit["complete_fold_count"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_patient_dir", required=True, type=Path)
    parser.add_argument("--data_root", type=Path)
    args = parser.parse_args(argv)
    data_root = (args.data_root or read_dataset_configuration("CHB")[2]).resolve()
    source = args.source_patient_dir.resolve()
    if source.name.lower() != "chb16":
        raise ValueError("Supply the original chb16 directory")
    experiment_root = ROOT / "experiments" / "CHB_sph300_sop900"
    work_root = ROOT / "evaluation" / "chb16_supplement_20261111"
    work_root.mkdir(parents=True, exist_ok=True)
    snapshot = source_snapshot(source, data_root)
    checked_write_json(experiment_root / "source_annotations/CHB/patient16.json", snapshot)
    note = "CHB16: add verified fold8; remove fold6 contaminated by the omitted 2162-2170s seizure"
    freeze_args = SimpleNamespace(revision_note=note, patient_ids=None, audit_only=False,
                                  prepare_complete_only=False, sop_second=900, sph_second=300, step=5, channels=18)
    begin_ready_amendment(freeze_args, experiment_root, data_root, read_dataset_configuration("CHB")[0])
    print("Experiment frozen; complete source annotations verified. Recovering fold8 chronology...", flush=True)
    recovery = recover_fold8(data_root, work_root)
    print("Interictal order verified. Preparing corrected SPH300/SOP900 folds...", flush=True)
    prepare_data(["--data_root", str(data_root), "--experiment_root", str(experiment_root),
                  "--short_record_policy", "complete", "--cluster_policy", "first",
                  "--amend_ready", "--revision_note", note])
    verification = verify_ready(experiment_root, data_root, snapshot)
    manifest = json.loads((experiment_root / "folds.json").read_text(encoding="utf-8"))
    new_plan = work_root / ("nested_training_plan_{}.json".format(json_digest([manifest, DEFAULT_MODELS])[:16]))
    if not new_plan.is_file():
        subprocess.run([sys.executable, str(ROOT / "train.py"), "--dry_run", "--models",
                        *DEFAULT_MODELS,
                        "--plan_output", str(new_plan)], check=True, cwd=str(ROOT))
    training_plan = json.loads(new_plan.read_text(encoding="utf-8"))
    if training_plan["expected_checkpoints"] != 306 * len(DEFAULT_MODELS) or any(case["checkpoint_exists"] for case in training_plan["splits"]):
        raise ValueError("Unexpected nested training/checkpoint state")
    for case in training_plan["splits"]:
        if case["patient_id"] == 16 and set(case["train_ids"] + [case["inner_val_id"], case["outer_test_id"]]) != {0, 2, 3, 4, 5, 8}:
            raise ValueError("Patient16 training plan contains an excluded seizure")
    replace_json(experiment_root / "nested_training_plan.json", training_plan)
    report = {
        "status": "ready", "training_started": False, "source_patient_directory": str(source),
        "source_annotation_snapshot": file_identity(experiment_root / "source_annotations/CHB/patient16.json"),
        "source_sha256": snapshot["fold8_source_sha256"], "seizure_onset_sec": 1909,
        "source_preictal_interval_sec": [709, 1609], "sph_sec": 300, "sop_sec": 900,
        "legacy_timeline_recovery": recovery, "verification": verification,
        "expected_checkpoints_per_model": 306, "expected_total_checkpoints": training_plan["expected_checkpoints"],
        "fold_manifest": file_identity(experiment_root / "folds.json"),
        "training_plan": file_identity(experiment_root / "nested_training_plan.json"),
    }
    replace_json(work_root / "completion.json", report)
    print(f"READY: patient16 [0,2,3,4,5,8]; 18 patients, 80 folds, {training_plan['expected_checkpoints']} planned weights; training not started.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
