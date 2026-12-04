"""Read immutable original arrays alongside newly recut preictal arrays."""

import json
from pathlib import Path

from EEG_eval.prediction_protocol import file_identity


def ordered_array_path(base, phase, fold, *, stft=False):
    stem = phase + ("_stft" if stft else "")
    return Path(base) / f"{stem}{fold}.npy"


def validate_ordered_eeg(raw, channels, phase, path):
    layouts = ((1280, channels), (channels, 1280))
    if (raw.shape[1:] not in layouts or not len(raw)
            or (phase == "val_interictal" and len(raw) != 180)):
        raise ValueError(f"Unexpected EEG shape {raw.shape} in {path}")


def validate_ordered_stft(stft, windows, channels, path):
    expected = (windows, channels, 114, 9)
    if stft.shape != expected:
        raise ValueError(f"Unexpected STFT shape {stft.shape} in {path}; expected {expected}")


def _reference(base, key):
    manifest = Path(base) / "array_references.json"
    if not manifest.is_file():
        return None
    content = json.loads(manifest.read_text(encoding="utf-8"))
    identity = content["files"].get(key)
    if identity is None:
        return None
    if file_identity(identity["path"]) != identity:
        raise ValueError("Referenced EEG/STFT array changed; prepare data again: {}".format(identity["path"]))
    return Path(identity["path"])


def raw_array_path(base, phase, fold):
    path = _reference(base, "{}{}".format(phase, fold)) or Path(base) / "{}{}.npy".format(phase, fold)
    receipt = Path(base) / "prepared_fold{}.json".format(fold)
    if phase == "preictal" and receipt.is_file():
        content = json.loads(receipt.read_text(encoding="utf-8"))
        identity = next(item for item in content["generated_files"] if Path(item["path"]).resolve() == path.resolve())
        if file_identity(path) != identity:
            raise ValueError("Prepared preictal array changed; prepare data again")
    return path


def stft_array_path(base, phase, fold):
    reference = _reference(base, "{}_stft{}".format(phase, fold))
    if reference is not None:
        return reference
    base = Path(base)
    candidates = [
        "{}_stft{}.npy".format(phase, fold),
        "{}{}_stft.npy".format(phase, fold),
        "stft_{}{}.npy".format(phase, fold),
        "stft_{}_{}.npy".format(phase, fold),
        "{}_{}_stft.npy".format(phase, fold),
    ]
    for name in candidates:
        if (base / name).is_file():
            return base / name
    hits = sorted({path for pattern in (
        "*{}*stft*{}*.npy".format(phase, fold),
        "*{}*{}*stft*.npy".format(phase, fold),
        "*stft*{}*{}*.npy".format(phase, fold),
    ) for path in base.glob(pattern)})
    if len(hits) == 1:
        return hits[0]
    raise FileNotFoundError("Expected one STFT file for {}{} in {}; found {}".format(phase, fold, base, hits))
