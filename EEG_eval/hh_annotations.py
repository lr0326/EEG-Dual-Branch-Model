"""Frozen HH manual labels, independent of executable preprocessing scripts.

Existing waveform-verified timelines retain the identities of their original
label sources. The checked catalog preserves those labels and identities after
the old preprocessing implementations are removed; EEG file checks stay strict.
"""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "EEG_preprocess/hh_seizure_annotations.json"
CATALOG_SHA256 = "cb8329f24ab6507ac8930eac203c8183625df2fba7653d0624256793ff7afaf2"
SOURCE_PATHS = ("EEG_preprocess/hh_preprocess.py",)
ANNOTATION_OVERRIDES = {1: ROOT / "EEG_preprocess/hh_patient1_annotations.json"}


def _catalog():
    content = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != CATALOG_SHA256:
        raise ValueError("Frozen HH seizure annotations changed; reverify the annotation sources")
    return content


def frozen_hh_annotation_identity(source):
    """Resolve only the two retired HH label sources to their frozen identities."""
    try:
        relative = Path(source).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return None
    if relative not in SOURCE_PATHS:
        return None
    record = next(row for row in _catalog()["sources"] if row["relative_path"] == relative)
    return record["original_identity"]


def hh_annotation_candidates(patient_id, fold_count):
    """Keep the original table order and fold-count disambiguation."""
    override = ANNOTATION_OVERRIDES.get(int(patient_id))
    if override is not None and override.is_file():
        content = json.loads(override.read_text(encoding="utf-8"))
        annotations = content["annotations"]
        if len(annotations) == fold_count:
            from EEG_eval.prediction_protocol import file_identity
            if content["patient_id"] != int(patient_id) or len(content["source_files"]) != fold_count:
                raise ValueError("HH annotation override has inconsistent patient or fold identities")
            if any(file_identity(source["path"]) != source for source in content["source_files"]):
                raise ValueError("HH annotation override sources changed; reverify the new EDF inputs")
            return [(override, [tuple(pair) for pair in annotations])]
    candidates, seen = [], set()
    for source in _catalog()["sources"]:
        annotations = source["seizure_time_list"].get(str(patient_id), [])
        key = tuple(tuple(pair) for pair in annotations)
        if len(annotations) == fold_count and key not in seen:
            seen.add(key)
            candidates.append((ROOT / source["relative_path"], list(key)))
    if not candidates:
        raise ValueError("No source annotation table matches all current patient folds")
    return candidates
