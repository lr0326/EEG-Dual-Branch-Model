"""Recover the position of cropped HH EDFs whose headers retain the source clock.

HH interictal exports can have the same EDF start date/time as their full source
recording. A cropped file's header therefore cannot establish its true position.
Three independent waveform probes must agree before using an absolute clock.
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, correlate, resample_poly, sosfiltfilt

from EEG_eval.prediction_protocol import file_identity, json_digest


def edf_header(path):
    path = Path(path).resolve()
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if fixed[:8].strip() != b"0":
            raise ValueError("Expected a 16-bit EDF file: {}".format(path))
        channels = int(fixed[252:256])
        header_bytes = int(fixed[184:192])
        variable = stream.read(header_bytes - 256)
    position = 0

    def fields(width, convert=str):
        nonlocal position
        result = [convert(variable[position + i * width:position + (i + 1) * width].decode("latin1").strip())
                  for i in range(channels)]
        position += channels * width
        return result

    labels = fields(16)
    fields(80)
    units = fields(8)
    physical_min, physical_max = fields(8, float), fields(8, float)
    digital_min, digital_max = fields(8, int), fields(8, int)
    fields(80)
    samples = fields(8, int)
    record_count, record_sec = int(fixed[236:244]), float(fixed[244:252])
    start = datetime.strptime((fixed[168:176] + b" " + fixed[176:184]).decode("ascii"),
                              "%d.%m.%y %H.%M.%S").replace(tzinfo=timezone.utc)
    if record_count < 1 or record_sec <= 0 or any(n < 1 for n in samples):
        raise ValueError("Invalid EDF record dimensions: {}".format(path))
    expected_bytes = header_bytes + record_count * sum(samples) * 2
    if path.stat().st_size != expected_bytes:
        raise ValueError("EDF payload does not match its record dimensions: {}".format(path))
    return {
        "path": str(path), "identity": file_identity(path), "start_epoch": start.timestamp(),
        "duration_sec": record_count * record_sec, "header_bytes": header_bytes,
        "record_count": record_count, "record_sec": record_sec, "labels": labels,
        "units": units, "physical_min": physical_min, "physical_max": physical_max,
        "digital_min": digital_min, "digital_max": digital_max, "samples_per_record": samples,
    }


def read_edf_channels(header, names, start_sec=0, end_sec=None):
    """Read selected EDF signals in volts without decoding the annotation channel."""
    end_sec = header["duration_sec"] if end_sec is None else end_sec
    signals, sample_rates = [], []
    samples = header["samples_per_record"]
    offsets = np.cumsum([0] + samples)
    mapped = np.memmap(header["path"], dtype="<i2", mode="r", offset=header["header_bytes"],
                       shape=(header["record_count"], int(offsets[-1])))
    try:
        for name in names:
            index = header["labels"].index(name)
            fs = samples[index] / header["record_sec"]
            left, right = round(start_sec * fs), round(end_sec * fs)
            if left < 0 or right <= left or right > header["record_count"] * samples[index]:
                raise ValueError("Requested EEG interval lies outside its EDF")
            first_record = left // samples[index]
            last_record = (right + samples[index] - 1) // samples[index]
            values = np.array(mapped[first_record:last_record, offsets[index]:offsets[index + 1]],
                              dtype=np.float64).reshape(-1)
            values = values[left - first_record * samples[index]:right - first_record * samples[index]]
            scale = (header["physical_max"][index] - header["physical_min"][index]) / (
                header["digital_max"][index] - header["digital_min"][index])
            values = (values - header["digital_min"][index]) * scale + header["physical_min"][index]
            unit = header["units"][index].replace("\xb5", "u").lower()
            if unit not in {"uv", "mv", "v"}:
                raise ValueError("Unknown EDF signal unit: {}".format(unit))
            signals.append(values * {"uv": 1e-6, "mv": 1e-3, "v": 1.0}[unit])
            sample_rates.append(fs)
    finally:
        mapped._mmap.close()
    if len(set(sample_rates)) != 1:
        raise ValueError("Selected EEG channels have different sample rates")
    return np.stack(signals), sample_rates[0]


def fingerprint(header, names, fs=64, cache_dir=None):
    recipe = {"source": header["identity"], "channels": names, "fs": fs, "fingerprint_version": 1}
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / (json_digest(recipe) + ".npy")
        receipt = path.with_suffix(".json")
        if receipt.is_file():
            previous = json.loads(receipt.read_text(encoding="utf-8"))
            if previous["recipe"] != recipe or file_identity(path) != previous["array"]:
                raise ValueError("HH waveform fingerprint cache changed")
            return np.load(path, allow_pickle=False)
    data, original_fs = read_edf_channels(header, names)
    if original_fs != int(original_fs):
        raise ValueError("Source EEG sample rate must be an integer")
    sos = butter(4, [4, 14], btype="bandpass", fs=original_fs, output="sos")
    data = sosfiltfilt(sos, data, axis=-1)
    result = resample_poly(data, fs, int(original_fs), axis=-1).astype(np.float32)
    if cache_dir is not None:
        with path.open("xb") as stream:
            np.save(stream, result, allow_pickle=False)
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump({"recipe": recipe, "array": file_identity(path)}, stream, indent=2)
    return result


def best_waveform_position(source, query):
    """Find a query using normalized cross-correlation, independent of EEG gain."""
    source, query = np.asarray(source, dtype=float), np.asarray(query, dtype=float)
    if len(query) > len(source) or not len(query):
        return None, 0.0
    query = query - query.mean()
    query_energy = np.sum(query ** 2)
    if query_energy <= 0:
        return None, 0.0
    cumulative = np.concatenate(([0.0], np.cumsum(source)))
    cumulative_square = np.concatenate(([0.0], np.cumsum(source ** 2)))
    count = len(query)
    sums = cumulative[count:] - cumulative[:-count]
    energy = cumulative_square[count:] - cumulative_square[:-count] - sums ** 2 / count
    denominator = np.sqrt(np.maximum(energy * query_energy, np.finfo(float).tiny))
    scores = correlate(source, query, mode="valid", method="fft") / denominator
    index = int(np.argmax(scores))
    return index, float(scores[index])


def match_cropped_record(source, cropped, fs=64, minimum_correlation=0.98, max_export_tail_sec=1.0):
    """Return a source offset only when three separated multichannel probes agree."""
    duration = cropped.shape[-1] / fs
    if duration < 30:
        raise ValueError("Not enough EEG to establish the crop's source clock")
    probe_starts = sorted({4 * fs, round((duration - 8) / 2 * fs), round((duration - 12) * fs)})
    channel = int(np.argmax(np.std(cropped, axis=-1)))
    offsets, checks = [], []
    refine_factor = 256 // fs
    refined_fs = fs * refine_factor
    for left in probe_starts:
        query = cropped[:, left:left + 8 * fs]
        index, score = best_waveform_position(source[channel], query[channel])
        # EDF crop offsets can be fractional seconds. At a reduced rate the nearest
        # coarse sample can have a sizeable phase error, so refine its position
        # at 256 Hz before accepting any waveform match.
        if index is None or score < 0.7:
            return None
        chunk_left = max(0, index - 4)
        chunk_right = min(source.shape[-1], index + query.shape[-1] + 4)
        refined_source = resample_poly(source[:, chunk_left:chunk_right], refine_factor, 1, axis=-1)
        refined_query = resample_poly(query, refine_factor, 1, axis=-1)[:, refined_fs:-refined_fs]
        refined_index, refined_score = best_waveform_position(refined_source[channel], refined_query[channel])
        if refined_index is None or refined_score < minimum_correlation:
            return None
        correlations = [float(np.corrcoef(first, second)[0, 1])
                        for first, second in zip(refined_source[:, refined_index:refined_index + refined_query.shape[-1]], refined_query)
                        if np.std(first) > 0 and np.std(second) > 0]
        correlation = float(np.median(correlations)) if correlations else 0.0
        if not np.isfinite(correlation) or correlation < minimum_correlation:
            return None
        offset = (chunk_left * refine_factor + refined_index - refined_fs - left * refine_factor) / refined_fs
        offsets.append(offset)
        checks.append({"crop_probe_start_sec": left / fs + 1,
                       "source_probe_start_sec": left / fs + 1 + offset,
                       "median_channel_correlation": correlation})
    if max(offsets) - min(offsets) > 1 / refined_fs + 1e-7:
        return None
    offset = float(np.median(offsets))
    exported_tail = max(0.0, offset + cropped.shape[-1] / fs - source.shape[-1] / fs)
    if offset < -1 / refined_fs or exported_tail > max_export_tail_sec + 1 / refined_fs:
        return None
    return {"offset_sec": offset, "clock_resolution_sec": 1 / refined_fs,
            "exported_tail_beyond_source_sec": exported_tail, "raw_waveform_checks": checks}


def scan_shared_waveforms(negative, positive, fs=64):
    """Search a positive interval with 4s probes on a 1s grid.

    This detects shared EEG lasting at least one 5s input window even when an
    export's position in the full source recording cannot be recovered. Its
    result concerns waveform overlap; it never invents an absolute timestamp.
    """
    from scipy.fft import irfft, next_fast_len, rfft
    count = 4 * fs
    if positive.shape[-1] < count or negative.shape[-1] < count:
        raise ValueError("Not enough EEG for the HH positive/negative overlap scan")
    fft_count = next_fast_len(negative.shape[-1] + count - 1)
    transforms, energies = {}, {}
    for channel in range(negative.shape[0]):
        values = np.asarray(negative[channel], dtype=float)
        cumulative = np.concatenate(([0.0], np.cumsum(values)))
        cumulative_square = np.concatenate(([0.0], np.cumsum(values ** 2)))
        sums = cumulative[count:] - cumulative[:-count]
        energies[channel] = np.maximum(cumulative_square[count:] - cumulative_square[:-count] - sums ** 2 / count, 0)
        transforms[channel] = rfft(values, fft_count)
    checked, maximum_coarse, maximum_refined = 0, 0.0, 0.0
    starts = sorted(set(range(0, positive.shape[-1] - count + 1, fs)) | {positive.shape[-1] - count})
    for left in starts:
        query = positive[:, left:left + count]
        channel = int(np.argmax(np.std(query, axis=-1)))
        centered = np.asarray(query[channel], dtype=float) - float(np.mean(query[channel]))
        energy = float(np.sum(centered ** 2))
        if energy <= 0:
            continue
        numerator = irfft(transforms[channel] * rfft(centered[::-1], fft_count), fft_count)[count - 1:negative.shape[-1]]
        scores = numerator / np.sqrt(np.maximum(energies[channel] * energy, np.finfo(float).tiny))
        index = int(np.argmax(scores))
        score = float(scores[index])
        checked += 1
        maximum_coarse = max(maximum_coarse, score)
        if score < 0.7:
            continue
        factor, trim = 256 // fs, 128
        chunk_left = max(0, index - 4)
        reference = resample_poly(negative[:, chunk_left:min(negative.shape[-1], index + count + 4)], factor, 1, axis=-1)
        refined_query = resample_poly(query, factor, 1, axis=-1)[:, trim:-trim]
        refined_index, refined_score = best_waveform_position(reference[channel], refined_query[channel])
        correlations = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(
            reference[:, refined_index:refined_index + refined_query.shape[-1]], refined_query)]
        correlation = float(np.median(correlations))
        maximum_refined = max(maximum_refined, correlation)
        if np.isfinite(correlation) and correlation >= 0.995 and min(correlations) >= 0.99:
            return {"shared_waveform": True, "positive_probe_start_sec": left / fs + 0.5,
                    "negative_probe_start_sec": (chunk_left * factor + refined_index) / 256,
                    "median_channel_correlation": correlation, "checked_probes": checked}
    return {"shared_waveform": False, "probe_duration_sec": 4, "probe_stride_sec": 1,
            "checked_probes": checked, "maximum_coarse_correlation": maximum_coarse,
            "maximum_refined_correlation": maximum_refined}


def recover_negative_clocks(records, names, progress=print, cache_dir=None, positive_ranges=None):
    """Align crops sharing a full EDF's original header; keep other records local."""
    full = [record for record in records if record["group"] == "seizure"]
    cache, result = {}, []
    for record in records:
        if record["group"] != "unseizure":
            continue
        candidates = [source for source in full if source["start_epoch"] == record["start_epoch"]]
        if not candidates:
            result.append({"source_file": record["path"], "identity": record["identity"],
                           "status": "independent_record_header", "header_start_epoch": record["start_epoch"]})
            continue
        progress("Align interictal crop: {}".format(Path(record["path"]).name), flush=True)
        query = fingerprint(record, names[:4], cache_dir=cache_dir)
        matches = []
        for source in candidates:
            key = source["path"]
            if key not in cache:
                cache[key] = fingerprint(source, names[:4], cache_dir=cache_dir)
            match = match_cropped_record(cache[key], query, max_export_tail_sec=record["record_sec"])
            if match is not None:
                matches.append({**match, "source_file": source["path"], "source_identity": source["identity"],
                                "start_epoch": source["start_epoch"] + match["offset_sec"]})
        if not matches:
            if positive_ranges is None:
                raise ValueError("A cropped HH interictal export needs a verified clock or a positive-waveform overlap scan")
            scans = []
            for source in full:
                for left, right in positive_ranges.get(source["path"], []):
                    key = source["path"]
                    if key not in cache:
                        cache[key] = fingerprint(source, names[:4], cache_dir=cache_dir)
                    progress("Scan possible shared EEG against {} [{:.3f}, {:.3f})".format(Path(source["path"]).name, left, right), flush=True)
                    scan = scan_shared_waveforms(query, cache[key][:, round(left * 64):round(right * 64)])
                    scans.append({"source_file": source["path"], "source_interval_sec": [left, right], **scan})
                    if scan["shared_waveform"]:
                        raise ValueError("New HH preictal EEG is also present in an interictal export; a data policy is required: {}".format(record["path"]))
            if not scans:
                raise ValueError("Cannot verify an unmatched HH interictal export without positive EEG probes")
            result.append({"source_file": record["path"], "identity": record["identity"],
                           "status": "waveform_verified_disjoint_export", "absolute_clock_verified": False,
                           "header_start_epoch": record["start_epoch"], "positive_overlap_scans": scans})
            continue
        if max(match["start_epoch"] for match in matches) - min(match["start_epoch"] for match in matches) > 1 / 32:
            raise ValueError("Conflicting waveform-derived interictal source clocks")
        selected = dict(matches[0])
        selected["full_source_file"] = selected.pop("source_file")
        result.append({"source_file": record["path"], "identity": record["identity"],
                       "status": "waveform_aligned_crop", "header_start_epoch": record["start_epoch"],
                       **selected})
    return result
