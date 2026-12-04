"""Cut ordered, fold-specific 15-minute segments from CHB/HH interictal EDFs."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The filtering and resampling paths do not require Numba's on-disk cache.
os.environ.setdefault("MNE_USE_NUMBA", "false")

import mne
import numpy as np

from EEG_eval.data_configuration import configure_prediction_paths, data_folder_name, folds_for_args, hh_experiment_root
from EEG_preprocess.chb_edf_file import CHBEdfFile, filter_eeg
from EEG_preprocess.offline_stft_precompute import compute_stft_batch_chb_style
from EEG_utils.eeg_utils import GetDataPath, GetInputChannel, GetPatientList, GetSeizureList
from scripts.hh_source_clock import edf_header

SAMPLE_RATE = 256
WINDOW_SECONDS = 5
SEGMENT_SECONDS = 900
SPH_SECONDS = 300
WINDOW_SAMPLES = WINDOW_SECONDS * SAMPLE_RATE
WINDOWS_PER_SEGMENT = SEGMENT_SECONDS // WINDOW_SECONDS
SEGMENT_SAMPLES = WINDOWS_PER_SEGMENT * WINDOW_SAMPLES


@dataclass(frozen=True)
class Source:
    path: Path
    channels: tuple
    folds: tuple


def hh_channel_order(patient_id, channels):
    profile = hh_experiment_root(ROOT, SPH_SECONDS, SEGMENT_SECONDS, [patient_id])
    order_file = profile / "channel_orders" / f"patient{patient_id}.json"
    order = tuple(json.loads(order_file.read_text(encoding="utf-8"))["recipe"]["channel_names"])
    if len(order) != channels or len(set(order)) != channels:
        raise ValueError(f"Invalid HH model channel order in {order_file}")
    return order


def inspect_edf(path, dataset, patient_id, hh_order):
    if dataset == "CHB":
        reader = CHBEdfFile(path, patient_id, ch_num=18)
        with reader._raw_data as raw:
            names = tuple(reader.get_pick_channels())
            available = raw.ch_names
            rates = {raw.info["sfreq"]}
            duration = raw.n_times / raw.info["sfreq"]
    else:
        header = edf_header(path)
        names = hh_order
        available = header["labels"]
        rates = {header["samples_per_record"][index] / header["record_sec"]
                 for index, name in enumerate(available) if name in names}
        duration = header["duration_sec"]
    if duration < SEGMENT_SECONDS:
        return names, 0
    missing = [name for name in names if available.count(name) != 1]
    if missing:
        raise ValueError(f"{path.name} has {len(missing)} missing or ambiguous model channels: {', '.join(missing)}")
    if len(rates) != 1:
        raise ValueError(f"{path.name} has mixed sampling rates among the selected channels")
    rate = rates.pop()
    if rate < SAMPLE_RATE:
        raise ValueError(f"{path.name} is {rate:g} Hz. The model requires {SAMPLE_RATE} Hz without upsampling.")
    return names, int(duration // SEGMENT_SECONDS)


def plan_sources(patient_dir, dataset, patient_id, fold_ids, channels):
    interictal_dir = patient_dir / "interictal"
    if not interictal_dir.is_dir():
        raise FileNotFoundError(f"EDF directory is missing: {interictal_dir}")
    edfs = sorted((path for path in interictal_dir.iterdir() if path.is_file() and path.suffix.lower() == ".edf"),
                  key=lambda path: (path.name.casefold(), path.name))
    hh_order = hh_channel_order(patient_id, channels) if dataset == "HH" else None
    plan = []
    assigned = 0
    for path in edfs:
        order, capacity = inspect_edf(path, dataset, patient_id, hh_order)
        selected = tuple(fold_ids[assigned:assigned + capacity])
        if selected:
            if len(order) != channels:
                raise ValueError(f"{path.name} has {len(order)} configured channels, expected {channels}")
            plan.append(Source(path, order, selected))
            assigned += len(selected)
        if assigned == len(fold_ids):
            return plan
    raise ValueError(f"Need {len(fold_ids)} complete 15-minute segments but found {assigned} in {interictal_dir}")


def write_segments(data, outputs, column_slice):
    if len(data) < len(outputs) * SEGMENT_SAMPLES:
        raise ValueError("Preprocessed EDF has fewer samples than planned")
    for index, output in enumerate(outputs):
        start = index * SEGMENT_SAMPLES
        clip = data[start:start + SEGMENT_SAMPLES].reshape(WINDOWS_PER_SEGMENT, WINDOW_SAMPLES, -1)
        if not np.isfinite(clip).all():
            raise ValueError("Preprocessed EDF contains non-finite values")
        output[:, :, column_slice] = clip


def spool_hh_samples(source, header, signals, scratch):
    """Decode record-aligned EDF blocks with MNE, in the requested channel order."""
    block_path = scratch / "eeg_block.edf"
    records_per_block = max(1, round(30 / header["record_sec"]))
    record_bytes = 2 * sum(header["samples_per_record"])
    sample_count = header["samples_per_record"][header["labels"].index(source.channels[0])]
    names = list(source.channels)
    total_records = header["record_count"]
    reported = 0
    with source.path.open("rb") as stream:
        block_header = bytearray(stream.read(header["header_bytes"]))
        # Read the original TAL channel separately. Short-lived block files
        # contain only its unused payload, so MNE treats it as an excluded lead.
        for index, label in enumerate(header["labels"]):
            if label == "EDF Annotations":
                start = 256 + index * 16
                block_header[start:start + 16] = b"TAL excluded    "
        for first in range(0, total_records, records_per_block):
            count = min(records_per_block, total_records - first)
            block_header[236:244] = f"{count:<8}".encode("ascii")
            with block_path.open("wb") as stream_out:
                stream_out.write(block_header)
                stream_out.write(stream.read(count * record_bytes))
            with mne.io.read_raw_edf(block_path, include=names, preload=False, verbose="ERROR") as block:
                if first == 0:
                    info = mne.pick_info(block.info, [block.ch_names.index(name) for name in names])
                start = first * sample_count
                signals[:, start:start + count * sample_count] = block.get_data(picks=names)
            decoded = first + count
            percent = 100 * decoded // total_records
            if percent // 10 > reported // 10:
                print(f"    EDF decode {percent}% ({decoded * header['record_sec']:.0f}/{header['duration_sec']:.0f} s)",
                      flush=True)
                reported = percent
    block_path.unlink()
    return info


def process_hh(source, outputs, scratch):
    header = edf_header(source.path)
    # In MNE 1.6, the annotation-only read allocates a temporary array as
    # large as all included signals. One included lead bounds that allocation.
    print("    Reading EDF annotations", flush=True)
    with mne.io.read_raw_edf(source.path, include=[source.channels[0]], preload=False,
                            encoding="latin1", verbose="ERROR") as annotations_raw:
        annotations = annotations_raw.annotations.copy()
        source_samples = annotations_raw.n_times
    scratch_file = scratch / "raw_eeg.bin"
    nchannels = len(source.channels)
    print(f"    Preparing waveform scratch ({nchannels * source_samples * 8 / 2**30:.1f} GiB)", flush=True)
    signals = np.memmap(scratch_file, mode="w+", dtype=np.float64,
                        shape=(nchannels, source_samples))
    try:
        print("    Decoding EDF", flush=True)
        info = spool_hh_samples(source, header, signals, scratch)
        # Filter complete channels in small batches. The EDF-read blocks
        # above are for I/O only and introduce no filter or window boundaries.
        print("    Filtering and resampling whole channels", flush=True)
        reported = 0
        for first in range(0, nchannels, 2):
            columns = slice(first, min(first + 2, nchannels))
            batch_info = mne.pick_info(info, list(range(columns.start, columns.stop)))
            with mne.io.RawArray(signals[columns], batch_info, copy="info", verbose="ERROR") as batch:
                batch.set_annotations(annotations, on_missing="ignore")
                filter_eeg(batch)
                if batch.info["sfreq"] > SAMPLE_RATE:
                    batch.resample(SAMPLE_RATE)
                data = batch.get_data(stop=len(outputs) * SEGMENT_SAMPLES).T
                write_segments(data, outputs, columns)
            percent = 100 * columns.stop // nchannels
            if percent // 10 > reported // 10:
                print(f"    Filter/resample {percent}% ({columns.stop}/{nchannels} channels)", flush=True)
                reported = percent
    finally:
        signals._mmap.close()
        scratch_file.unlink()


@contextmanager
def staged_patient(destination):
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / ".val_interictal.lock"
    lock.touch(exist_ok=False)
    try:
        with TemporaryDirectory(dir=destination, prefix=".val_interictal-") as directory:
            yield Path(directory)
    finally:
        lock.unlink()


def array_pairs(folds):
    return [(f"val_interictal{fold}.npy", f"val_interictal_stft{fold}.npy") for fold in folds]


def write_stft(raw_path, stft_path, channels):
    expected_shape = (WINDOWS_PER_SEGMENT, WINDOW_SAMPLES, channels)
    with ExitStack() as work:
        raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        work.callback(raw._mmap.close)
        if raw.shape != expected_shape or not np.issubdtype(raw.dtype, np.floating):
            raise ValueError(f"{raw_path} must contain floating-point EEG with shape {expected_shape}; got {raw.shape}, {raw.dtype}")
        windows_per_batch = 16
        for start in range(0, WINDOWS_PER_SEGMENT, windows_per_batch):
            windows = raw[start:start + windows_per_batch].astype(np.float32, copy=False)
            if not np.isfinite(windows).all():
                raise ValueError(f"{raw_path} contains non-finite EEG values")
            features = compute_stft_batch_chb_style(windows.transpose(0, 2, 1), fs=SAMPLE_RATE)
            if not np.isfinite(features).all():
                raise ValueError(f"{raw_path} produced non-finite STFT features")
            if start == 0:
                output = np.lib.format.open_memmap(stft_path, mode="w+", dtype=np.float32,
                                                   shape=(WINDOWS_PER_SEGMENT, *features.shape[1:]))
                work.callback(output._mmap.close)
            output[start:start + len(features)] = features
        output.flush()


def backfill_stft(destination, fold_ids, channels, overwrite, dry_run):
    pairs = array_pairs(fold_ids)
    missing = [raw_name for raw_name, _ in pairs if not (destination / raw_name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing time-domain arrays in {destination}: {', '.join(missing)}")
    if dry_run:
        for raw_name, stft_name in pairs:
            if overwrite or not (destination / stft_name).exists():
                print(f"  {stft_name} <- {raw_name}", flush=True)
        return
    with staged_patient(destination) as staged:
        pending = [(raw_name, stft_name) for raw_name, stft_name in pairs
                   if overwrite or not (destination / stft_name).exists()]
        for raw_name, stft_name in pending:
            print(f"  Computing {stft_name} from {raw_name}", flush=True)
            write_stft(destination / raw_name, staged / stft_name, channels)
        for _, stft_name in pending:
            (staged / stft_name).replace(destination / stft_name)


def write_patient(plan, dataset, patient_id, destination, channels, overwrite, scratch_root=None):
    pairs = array_pairs(fold for source in plan for fold in source.folds)
    with staged_patient(destination) as staged, ExitStack() as work:
        file_names = [name for pair in pairs for name in pair]
        existing = [name for name in file_names if (destination / name).exists()]
        if existing and not overwrite:
            raise FileExistsError(f"{destination} already contains {', '.join(existing)}. "
                                  "Use --stft-only to add missing STFT arrays or --overwrite to regenerate both.")
        scratch = staged
        if dataset == "HH" and scratch_root is not None:
            scratch_root.mkdir(parents=True, exist_ok=True)
            scratch = Path(work.enter_context(TemporaryDirectory(dir=scratch_root, prefix="hh-eeg-")))
            print(f"  HH waveform scratch: {scratch}", flush=True)
        for source in plan:
            print(f"  Filtering {source.path.name}", flush=True)
            with ExitStack() as stack:
                outputs = []
                for raw_name, _ in array_pairs(source.folds):
                    output = np.lib.format.open_memmap(staged / raw_name, mode="w+", dtype=np.float32,
                                                      shape=(WINDOWS_PER_SEGMENT, WINDOW_SAMPLES, channels))
                    stack.callback(output._mmap.close)
                    outputs.append(output)
                if dataset == "CHB":
                    reader = CHBEdfFile(source.path, patient_id, ch_num=channels)
                    with reader._raw_data:
                        write_segments(reader.get_preprocessed_data(), outputs, slice(None))
                else:
                    process_hh(source, outputs, scratch)
                for output in outputs:
                    output.flush()
        for raw_name, stft_name in pairs:
            print(f"  Computing {stft_name}", flush=True)
            write_stft(staged / raw_name, staged / stft_name, channels)
        for name in file_names:
            (staged / name).replace(destination / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", dest="dataset_name", required=True, choices=("CHB", "HH"))
    parser.add_argument("--patient-ids", nargs="+", type=int, help="default: all patients in the active fold manifest")
    parser.add_argument("--data-root", type=Path, help="default: this project's configured dataset root")
    parser.add_argument("--output-root", type=Path, help="default: save inside each source patient directory")
    parser.add_argument("--scratch-root", type=Path, help="HH temporary waveform directory, preferably on a separate SSD")
    parser.add_argument("--stft-only", action="store_true", help="create missing STFT arrays from existing val_interictalK.npy files")
    parser.add_argument("--dry-run", action="store_true", help="check inputs and print the planned outputs")
    parser.add_argument("--overwrite", action="store_true", help="replace existing val_interictal arrays for selected folds")
    args = parser.parse_args(argv)
    args.sph_second, args.sop_second = SPH_SECONDS, SEGMENT_SECONDS
    args.target_preictal_interval = SEGMENT_SECONDS // 60
    args.fold_manifest = args.timeline_root = args.checkpoint_dir = None
    configure_prediction_paths(args, ROOT)
    dataset = args.dataset_name
    fold_map = folds_for_args(args, GetSeizureList(dataset))
    patient_ids = list(dict.fromkeys(args.patient_ids or map(int, fold_map)))
    unknown = [patient_id for patient_id in patient_ids if str(patient_id) not in fold_map]
    if unknown:
        parser.error(f"No active {dataset} folds for patient IDs {unknown}")

    data_root = (args.data_root or Path(GetDataPath(dataset))).resolve()
    output_root = (args.output_root or data_root).resolve()
    names = GetPatientList(dataset)
    failures = []
    with mne.use_log_level("ERROR"):
        for patient_id in patient_ids:
            name = names[str(patient_id)]
            channels = GetInputChannel(dataset, patient_id, 18 if dataset == "CHB" else 0)
            fold_ids = sorted(fold_map[str(patient_id)])
            folder = data_folder_name(SEGMENT_SECONDS // 60, WINDOW_SECONDS, channels, SPH_SECONDS)
            destination = output_root / name / folder
            print(f"[{dataset} {name}] {len(fold_ids)} folds, {channels} channels -> {destination}", flush=True)
            try:
                if args.stft_only:
                    backfill_stft(destination, fold_ids, channels, args.overwrite, args.dry_run)
                    continue
                plan = plan_sources(data_root / name, dataset, patient_id, fold_ids, channels)
                for source in plan:
                    for index, (raw_name, stft_name) in enumerate(array_pairs(source.folds)):
                        print(f"  {raw_name}, {stft_name} <- {source.path.name} "
                              f"[{index * SEGMENT_SECONDS}, {(index + 1) * SEGMENT_SECONDS}) s", flush=True)
                if not args.dry_run:
                    write_patient(plan, dataset, patient_id, destination, channels, args.overwrite, args.scratch_root)
            except (OSError, ValueError, RuntimeError, MemoryError) as error:
                failures.append(name)
                print(f"[{dataset} {name}] ERROR: {error}", file=sys.stderr, flush=True)
    action = "planned" if args.dry_run else "processed"
    print(f"{dataset}: {len(patient_ids) - len(failures)}/{len(patient_ids)} patients {action}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
