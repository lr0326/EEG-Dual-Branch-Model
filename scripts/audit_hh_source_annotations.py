"""Compare verified HH target annotations with all source EDF event labels."""

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from EEG_eval.prediction_protocol import file_identity, load_timeline
from EEG_eval.data_configuration import hh_experiment_root
from scripts.audit_prediction_inputs import read_dataset_configuration
from scripts.hh_source_clock import edf_header
from scripts.prepare_chb_prediction_data import checked_write_json, replace_json
from scripts.prepare_hh_prediction_data import plan_hh_windows


def edf_annotations(header):
    samples = header["samples_per_record"]
    offsets = np.cumsum([0] + samples)
    result = []
    mapped = np.memmap(header["path"], dtype="<i2", mode="r", offset=header["header_bytes"],
                       shape=(header["record_count"], int(offsets[-1])))
    try:
        for index, label in enumerate(header["labels"]):
            if label != "EDF Annotations":
                continue
            payload = np.array(mapped[:, offsets[index]:offsets[index + 1]], dtype="<i2").tobytes()
            for block in payload.split(b"\x00"):
                fields = block.split(b"\x14")
                descriptions = [field for field in fields[1:] if field.strip()]
                if not descriptions:
                    continue
                timing = fields[0].split(b"\x15")
                onset = float(timing[0])
                duration = float(timing[1]) if len(timing) > 1 and timing[1] else 0.0
                for value in descriptions:
                    description = value.decode("utf-8", errors="replace")
                    result.append({"onset_sec": onset, "duration_sec": duration, "description": description})
    finally:
        mapped._mmap.close()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", type=Path, default=ROOT / "experiments" / "HH_sph300_sop900")
    parser.add_argument("--legacy_timeline_root", type=Path, default=ROOT / "evaluation" / "timelines_annotated")
    parser.add_argument("--patient_ids", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    if args.experiment_root.resolve() == (ROOT / "experiments/HH_sph300_sop900").resolve():
        args.experiment_root = hh_experiment_root(ROOT, 300, 900, args.patient_ids)
    settings_path = args.experiment_root / "preparation_settings.json"
    if settings_path.is_file() and args.legacy_timeline_root.resolve() == (ROOT / "evaluation/timelines_annotated").resolve():
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        args.legacy_timeline_root = Path(settings["legacy_timeline_root"])
    names, folds, data_root = read_dataset_configuration("HH")
    results, snapshots = [], []
    for pid in args.patient_ids:
        records = []
        for group in ("seizure", "seizure-supplement"):
            for path in sorted((data_root / names[str(pid)] / group).glob("*.edf")):
                header = edf_header(path)
                snapshot = args.experiment_root / "source_annotations" / "HH" / ("patient{}".format(pid)) / (path.name + ".json")
                recipe = {"source": header["identity"], "version": 1}
                if snapshot.is_file():
                    content = json.loads(snapshot.read_text(encoding="utf-8"))
                    if content["recipe"] != recipe:
                        raise ValueError("Source EDF annotations changed")
                else:
                    content = {"recipe": recipe, "annotations": edf_annotations(header)}
                    checked_write_json(snapshot, content)
                events = [event for event in content["annotations"] if re.search(
                    r"\b(?:onset|seizure|sz)\b", event["description"], flags=re.I)]
                records.append({**header, "group": group, "events": events, "annotation_snapshot": file_identity(snapshot)})
                snapshots.append(file_identity(snapshot))
        by_path = {record["path"]: record for record in records}
        for fold in folds[str(pid)]:
            old = load_timeline(args.legacy_timeline_root / "HH" /
                                 ("patient{}".format(pid)) / ("fold{}.json".format(fold)))
            annotation = old["verification"]["preictal_annotation"]
            target = by_path[str(Path(annotation["source_file"]).resolve())]
            onset = annotation["annotated_onset_sec_in_source"]
            plan = plan_hh_windows(target["start_epoch"] + onset, 300, 900, records, target["path"])
            conflicts = []
            for record in records:
                for event in record["events"]:
                    relevant = [piece for window in plan["windows"] for piece in window["fragments"]
                                if piece["source_file"] == record["path"]
                                and piece["source_start_sec"] <= event["onset_sec"] < piece["source_end_sec"]]
                    if relevant:
                        conflicts.append({"source_file": record["path"], **event})
            nearby = sorted((event for event in target["events"] if abs(event["onset_sec"] - onset) <= 15),
                            key=lambda event: abs(event["onset_sec"] - onset))
            row = {"patient_id": pid, "fold_id": fold, "target_source_file": target["path"],
                   "verified_table_onset_sec": onset, "nearby_edf_events": nearby,
                   "events_inside_new_positive": conflicts}
            results.append(row)
            if not args.quiet:
                print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {
        "dataset": "HH", "sph_sec": 300, "sop_sec": 900, "folds": results,
        "source_annotation_snapshots": snapshots,
        "folds_with_events_inside_new_positive": sum(bool(row["events_inside_new_positive"]) for row in results)}
    destination = args.experiment_root / "source_annotation_comparison.json"
    if not destination.is_file() or json.loads(destination.read_text(encoding="utf-8")) != report:
        manifest_path = args.experiment_root / "folds.json"
        if manifest_path.is_file() and json.loads(manifest_path.read_text(encoding="utf-8")).get("status") == "ready":
            raise ValueError("A ready HH annotation audit is immutable; use a new experiment")
        replace_json(destination, report)
    print("HH source annotation audit: {} target folds; {} windows contain additional seizure labels".format(
        len(results), report["folds_with_events_inside_new_positive"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
