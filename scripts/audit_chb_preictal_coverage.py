"""Audit every annotated CHB seizure without changing data or training splits.

Use real EDF clocks and all official per-case summary annotations. Outputs are
an evidence JSON and a human-readable report; no EEG arrays are generated.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3",
    "C3-P3", "P3-O1", "FZ-CZ", "CZ-PZ", "FP2-F4", "F4-C4",
    "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
]
EPS = 1e-6


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(path):
    path = Path(path)
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def parse_summary(text):
    """Read repeated, optionally numbered seizure start/end pairs per EDF."""
    records = {}
    for block in re.split(r"File Name:\s*", text)[1:]:
        filename = block.splitlines()[0].strip()
        declared = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        starts = re.findall(r"Seizure(?:\s+\d+)? Start Time:\s*(\d+)\s*seconds", block)
        ends = re.findall(r"Seizure(?:\s+\d+)? End Time:\s*(\d+)\s*seconds", block)
        if declared is None or len(starts) != len(ends) or len(starts) != int(declared[1]):
            raise ValueError("Incomplete/count-mismatched summary entry: " + filename)
        if filename in records:
            raise ValueError("Duplicate summary entry: " + filename)
        clock = re.search(r"File Start Time:\s*(\d+:\d+:\d+)", block)
        records[filename] = {
            "seizures": list(zip(map(int, starts), map(int, ends))),
            "summary_start_clock": clock[1] if clock else None,
        }
    if not records:
        raise ValueError("No EDF entries in summary")
    return records


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if not result or start > result[-1][1] + EPS:
            result.append([start, end])
        else:
            result[-1][1] = max(result[-1][1], end)
    return result


def interval_seconds(intervals):
    return sum(end - start for start, end in union(intervals))


def intersect(first, second):
    first, second = union(first), union(second)
    result, i, j = [], 0, 0
    while i < len(first) and j < len(second):
        left, right = max(first[i][0], second[j][0]), min(first[i][1], second[j][1])
        if right > left + EPS:
            result.append([left, right])
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return result


def missing_intervals(start, end, coverage):
    gaps, cursor = [], start
    for left, right in intersect([[start, end]], coverage):
        if left > cursor + EPS:
            gaps.append([cursor, left])
        cursor = max(cursor, right)
    if cursor < end - EPS:
        gaps.append([cursor, end])
    return gaps


def normalize_channel(name):
    # MNE disambiguates duplicate bipolar labels, e.g. T8-P8-0/T8-P8-1.
    return re.sub(r"-\d+$", "", name.strip().upper())


def parse_binary_seizures(data, sample_rate=256):
    """Decode MIT/WFDB annotation timing, including signed word-swapped SKIP.

    Format reference: https://wfdb.io/spec/annotation-files.html
    Codes 32/33 are the '[' / ']' onset and offset markers used by CHB.
    """
    offset, sample = 0, 0
    starts, ends = [], []
    while offset + 2 <= len(data):
        word = int.from_bytes(data[offset:offset + 2], "little")
        offset += 2
        if word == 0:
            break
        code, delta = word >> 10, word & 1023
        if code == 59:
            if offset + 4 > len(data):
                raise ValueError("Truncated WFDB SKIP")
            value = (int.from_bytes(data[offset:offset + 2], "little") << 16) | int.from_bytes(data[offset + 2:offset + 4], "little")
            sample += value if value < 2 ** 31 else value - 2 ** 32
            offset += 4
        elif code == 63:
            offset += delta + delta % 2
        elif code not in (60, 61, 62):
            sample += delta
            if code == 32:
                starts.append(sample / sample_rate)
            elif code == 33:
                ends.append(sample / sample_rate)
    if len(starts) != len(ends) or any(start >= end for start, end in zip(starts, ends)):
        raise ValueError("Unpaired or invalid WFDB seizure markers")
    return list(zip(starts, ends))


def edf_layout(path):
    """Validate declared payload length independently of MNE header parsing."""
    with Path(path).open("rb") as stream:
        fixed = stream.read(256)
        header_bytes = int(fixed[184:192])
        count = int(fixed[236:244])
        duration = float(fixed[244:252])
        channels = int(fixed[252:256])
        stream.seek(256 + 216 * channels)
        samples = [int(stream.read(8)) for _ in range(channels)]
    expected = header_bytes + count * sum(samples) * 2 if count >= 0 else None
    return {
        "header_bytes": header_bytes, "data_record_count": count,
        "data_record_duration_sec": duration,
        "expected_size": expected, "size_matches_header": expected == Path(path).stat().st_size,
        "channel_sample_rates_hz": [n / duration for n in samples],
    }


def inventory_patient(folder, root, checksums, verified_summary_dir=None):
    import mne

    summary_path = folder / (folder.name + "-summary.txt")
    if not summary_path.is_file():
        summary_path = root / (folder.name + "-summary.txt")
    entries = parse_summary(summary_path.read_text(encoding="utf-8", errors="strict"))
    expected_sha = checksums.get(summary_path.relative_to(root).as_posix())
    summary_verification = {"local_sha256": digest(summary_path), "expected_sha256": expected_sha}
    if expected_sha and summary_verification["local_sha256"] != expected_sha:
        official_path = verified_summary_dir / summary_path.name if verified_summary_dir else None
        if official_path is None or not official_path.is_file() or digest(official_path) != expected_sha:
            raise ValueError("Supply --verified_summary_dir with a checksum-matching official copy: " + str(summary_path))
        official_entries = parse_summary(official_path.read_text(encoding="utf-8"))
        local_events = {name: entry["seizures"] for name, entry in entries.items() if entry["seizures"]}
        official_events = {name: entry["seizures"] for name, entry in official_entries.items() if entry["seizures"]}
        if local_events != official_events:
            raise ValueError("Local and official seizure annotations disagree: " + str(summary_path))
        summary_verification.update({"official_copy": identity(official_path),
                                     "seizure_annotations_match_official": True})
        # Some edited summaries omit nonseizure EDF entries, or add clocks.
        # Keep local clocks as context; event times are verified against official.
        for name, entry in official_entries.items():
            entries.setdefault(name, entry)
    else:
        summary_verification["seizure_annotations_match_official"] = bool(expected_sha)
    sources = []
    for path in sorted(folder.glob("*.edf")):
        row = {**identity(path), "name": path.name, "case_id": folder.name,
               "summary_entry": entries.get(path.name)}
        try:
            with mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR") as raw:
                if raw.info["meas_date"] is None:
                    raise ValueError("No EDF recording timestamp")
                channel_map = {}
                for name in raw.ch_names:
                    channel_map.setdefault(normalize_channel(name), name)
                row.update({
                    "start_epoch": raw.info["meas_date"].timestamp(),
                    "duration_sec": raw.n_times / float(raw.info["sfreq"]),
                    "sample_rate_hz": float(raw.info["sfreq"]),
                    "channel_names": raw.ch_names, "channel_map": channel_map,
                    "missing_channels": [name for name in CHANNELS if name not in channel_map],
                    "annotation_known": path.name in entries,
                    "layout": edf_layout(path),
                })
                row["end_epoch"] = row["start_epoch"] + row["duration_sec"]
                row["data_usable"] = row["layout"]["size_matches_header"]
                row["channel_compatible"] = not row["missing_channels"] and all(
                    rate >= 256 and abs(rate / 256 - round(rate / 256)) < EPS
                    for name, rate in zip(raw.ch_names, row["layout"]["channel_sample_rates_hz"])
                    if normalize_channel(name) in CHANNELS
                )
                if not row["data_usable"]:
                    row["read_error"] = "EDF payload length differs from header"
        except Exception as exc:
            row.update({"read_error": str(exc), "data_usable": False})
        sources.append(row)
    by_name = {row["name"]: row for row in sources}
    events = []
    for name, annotation in entries.items():
        source = by_name.get(name)
        binary_path = folder / (name + ".seizures")
        binary_pairs = None
        if annotation["seizures"]:
            if not binary_path.is_file():
                raise FileNotFoundError("Missing binary seizure annotation: " + str(binary_path))
            expected_binary_sha = checksums.get(binary_path.relative_to(root).as_posix())
            if expected_binary_sha and digest(binary_path) != expected_binary_sha:
                raise ValueError("Binary annotations differ from SHA256SUMS: " + str(binary_path))
            binary_pairs = parse_binary_seizures(binary_path.read_bytes())
            if len(binary_pairs) != len(annotation["seizures"]):
                raise ValueError("Summary/binary seizure counts disagree: " + name)
        for number, (start, end) in enumerate(annotation["seizures"], 1):
            events.append({
                "case_id": folder.name, "patient_id": int(folder.name[3:]),
                "source_file": name, "source_path": str(folder / name),
                "file_seizure_number": number,
                "event_id": "{}/{}#{}".format(folder.name, name, number),
                "onset_sec_in_file": start, "end_sec_in_file": end,
                "onset_epoch": source["start_epoch"] + start if source and "start_epoch" in source else None,
                "end_epoch": source["start_epoch"] + end if source and "start_epoch" in source else None,
                "annotation_valid": bool(source and source.get("data_usable")
                                         and 0 <= start < end <= source["duration_sec"] + EPS),
                "annotation_source": identity(summary_path), "annotation_verification": summary_verification,
                "binary_annotation_source": identity(binary_path),
                "binary_onset_sec_in_file": binary_pairs[number - 1][0],
                "binary_end_sec_in_file": binary_pairs[number - 1][1],
                "annotation_conflict": tuple(binary_pairs[number - 1]) != (start, end),
            })
    events.sort(key=lambda event: (event["onset_epoch"] is None, event["onset_epoch"] or 0,
                                   event["source_file"], event["file_seizure_number"]))
    for number, event in enumerate(events, 1):
        event["seizure_number"] = number
    issues = [{"case_id": folder.name, "file": name, "issue": "summary lists missing EDF"}
              for name in entries if name not in by_name]
    issues.extend({"case_id": folder.name, "file": row["name"], "issue": row.get("read_error", "no summary annotation")}
                  for row in sources if row.get("read_error") or not row.get("annotation_known"))
    return sources, events, issues


def clock(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if epoch is not None else None


def audit_event(event, records, events, sph=300, sop=900, step=5):
    row = {**event, "sph_sec": sph, "sop_sec": sop, "step_sec": step,
           "recording_clock": clock(event["onset_epoch"]),
           "target_start_sec_in_file": event["onset_sec_in_file"] - sph - sop,
           "target_end_sec_in_file": event["onset_sec_in_file"] - sph,
           "project_source_fold_ids": [], "in_current_training_manifest": False}
    if event["onset_epoch"] is None:
        row.update({"can_extract_clean_900s": False, "pipeline_complete": False,
                    "time_complete": None, "available_window_count": None,
                    "available_window_duration_sec": None, "missing_recording_sec": None,
                    "ictal_overlap_sec": None, "reasons": ["目标 EDF 缺失或记录时钟不可读"],
                    "_valid_segments": [], "_valid_windows": [], "source_records": [],
                    "missing_intervals": [], "ictal_overlaps": [], "channel_issues": []})
        return row
    onset = event["onset_epoch"]
    left, right = onset - sph - sop, onset - sph
    row.update({"target_start_epoch": left, "target_end_epoch": right,
                "target_start_clock": clock(left), "target_end_clock": clock(right)})
    candidates = sorted((record for record in records if "start_epoch" in record
                         and record["start_epoch"] < right and record["end_epoch"] > left),
                        key=lambda record: (record["name"] != event["source_file"], record["start_epoch"]))
    usable = [record for record in candidates if record.get("data_usable")]
    row["source_records"] = [record["name"] for record in sorted(candidates, key=lambda r: r["start_epoch"])]
    coverage = [[record["start_epoch"], record["end_epoch"]] for record in usable]
    gaps = missing_intervals(left, right, coverage)
    row["missing_intervals"] = [
        {"start_relative_sec": start - onset, "end_relative_sec": end - onset, "duration_sec": end - start}
        for start, end in gaps
    ]
    row["missing_recording_sec"] = interval_seconds(gaps)
    row["recorded_duration_sec"] = sop - row["missing_recording_sec"]
    row["time_complete"] = not gaps
    ictals = [other for other in events if other["event_id"] != event["event_id"]
              and other["onset_epoch"] is not None and other["onset_epoch"] < right
              and other["end_epoch"] > left]
    row["ictal_overlaps"] = [
        {"event_id": other["event_id"], "start_relative_sec": other["onset_epoch"] - onset,
         "end_relative_sec": other["end_epoch"] - onset,
         "overlap_sec": min(right, other["end_epoch"]) - max(left, other["onset_epoch"])}
        for other in ictals
    ]
    row["ictal_overlap_sec"] = interval_seconds([
        [max(left, other["onset_epoch"]), min(right, other["end_epoch"])] for other in ictals
    ])
    channel_coverage = [[record["start_epoch"], record["end_epoch"]] for record in usable
                        if record["channel_compatible"] and record["annotation_known"]]
    channel_gaps = missing_intervals(left, right, channel_coverage)
    row["channel_issues"] = [
        {"source_file": record["name"], "missing_channels": record["missing_channels"],
         "sample_rate_hz": record["sample_rate_hz"], "annotation_known": record["annotation_known"]}
        for record in usable if not record["channel_compatible"] or not record["annotation_known"]
    ]
    valid_windows, boundary_windows, no_data_windows, ictal_windows, channel_windows = [], 0, 0, 0, 0
    expected = int((sop - step) // step) + 1
    for index in range(expected):
        start, end = left + index * step, left + (index + 1) * step
        containing = [record for record in usable if record["start_epoch"] <= start + EPS
                      and record["end_epoch"] >= end - EPS]
        if not containing:
            no_data_windows += 1
            if not missing_intervals(start, end, coverage):
                boundary_windows += 1
            continue
        if any(start < other["end_epoch"] and end > other["onset_epoch"] for other in ictals):
            ictal_windows += 1
            continue
        source = next((record for record in containing if record["channel_compatible"]
                       and record["annotation_known"]), None)
        if source is None:
            channel_windows += 1
            continue
        valid_windows.append({"source_file": source["name"], "source_path": source["path"],
                              "source_start_sec": start - source["start_epoch"],
                              "start_epoch": start, "end_epoch": end})
    row.update({
        "expected_window_count": expected, "available_window_count": len(valid_windows),
        "available_window_duration_sec": len(valid_windows) * step,
        "no_data_window_count": no_data_windows, "cross_file_boundary_window_count": boundary_windows,
        "rejected_ictal_window_count": ictal_windows, "rejected_channel_window_count": channel_windows,
        "can_extract_clean_900s": bool(row["time_complete"] and not ictals and not channel_gaps
                                       and event["annotation_valid"]),
        "pipeline_complete": bool(len(valid_windows) == expected and event["annotation_valid"]),
        "_valid_segments": union([[window["start_epoch"], window["end_epoch"]] for window in valid_windows]),
        "_valid_windows": valid_windows,
    })
    reasons = []
    if gaps:
        reasons.append("原始记录缺失 {:g} 秒（{:d} 处）".format(row["missing_recording_sec"], len(gaps)))
    if ictals:
        reasons.append("前期包含其他发作 {:g} 秒（{:d} 次）".format(row["ictal_overlap_sec"], len(ictals)))
    if row["channel_issues"]:
        reasons.append("覆盖EDF的导联与现有18双极通道直接选取规则不匹配、采样率不兼容或标注缺失")
    if boundary_windows:
        reasons.append("{:d} 个5秒窗口跨连续EDF边界，现有切窗代码不支持".format(boundary_windows))
    if not event["annotation_valid"]:
        reasons.append("目标发作标注超出 EDF 或目标 EDF 不完整")
    row["reasons"] = reasons
    if event.get("annotation_conflict"):
        row["reasons"].append("发作标注冲突：summary起点{:g}秒，二进制起点{:g}秒，需确认截取区间".format(
            event["onset_sec_in_file"], event["binary_onset_sec_in_file"]))
        # Preserve factual coverage, but do not choose a training definition.
        if row["can_extract_clean_900s"]:
            row["can_extract_clean_900s"] = None
        if row["pipeline_complete"]:
            row["pipeline_complete"] = None
        alternative = dict(event, onset_sec_in_file=event["binary_onset_sec_in_file"],
                           end_sec_in_file=event["binary_end_sec_in_file"], annotation_conflict=False)
        shift = event["binary_onset_sec_in_file"] - event["onset_sec_in_file"]
        alternative["onset_epoch"] += shift
        alternative["end_epoch"] += event["binary_end_sec_in_file"] - event["end_sec_in_file"]
        alternative_row = audit_event(alternative, records, events, sph, sop, step)
        row["alternative_binary_timing"] = {key: alternative_row[key] for key in (
            "target_start_sec_in_file", "target_end_sec_in_file", "target_start_clock", "target_end_clock",
            "missing_recording_sec", "ictal_overlap_sec", "time_complete", "can_extract_clean_900s",
            "pipeline_complete", "available_window_count", "reasons")}
    return row


def mark_clusters(rows):
    """Cluster actual shared clean input EEG; retain the first event in time."""
    parent = list(range(len(rows)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    neighbors = defaultdict(list)
    for i, first in enumerate(rows):
        for j, second in enumerate(rows[i + 1:], i + 1):
            if first["case_id"] != second["case_id"]:
                continue
            shared = interval_seconds(intersect(first["_valid_segments"], second["_valid_segments"]))
            if shared > EPS:
                parent[find(j)] = find(i)
                neighbors[i].append({"event_id": second["event_id"], "shared_sec": shared})
                neighbors[j].append({"event_id": first["event_id"], "shared_sec": shared})
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    for indices in groups.values():
        first_index = min(indices, key=lambda i: (rows[i]["onset_epoch"] is None,
                                                rows[i]["onset_epoch"] or 0))
        first = rows[first_index]
        for i in indices:
            row = rows[i]
            row["shared_preictal_events"] = neighbors[i]
            row["cluster_first_event_id"] = first["event_id"]
            row["retained_under_cluster_first"] = i == first_index
            row["eligible_under_policy"] = row["pipeline_complete"] and i == first_index
            row["policy_exclusion_reason"] = ("与簇内首次发作共享前期EEG，按规则保留 " + first["event_id"]
                                                if i != first_index else "")


def spot_check_payload(rows, records):
    import mne

    by_source = defaultdict(list)
    record_map = {record["path"]: record for record in records}
    for row in rows:
        grouped = defaultdict(list)
        for window in row["_valid_windows"]:
            grouped[window["source_path"]].append(window)
        for path, windows in grouped.items():
            for index in sorted({0, len(windows) // 2, len(windows) - 1}):
                by_source[path].append((row, windows[index]))
        row["waveform_spot_checks"] = []
    for path, requests in by_source.items():
        record = record_map[path]
        try:
            with mne.io.read_raw_edf(path, preload=False, verbose="ERROR") as raw:
                picks = [record["channel_map"][name] for name in CHANNELS]
                for row, window in requests:
                    start = round(window["source_start_sec"] * raw.info["sfreq"])
                    count = round(row["step_sec"] * raw.info["sfreq"])
                    data = raw.get_data(picks=picks, start=start, stop=start + count)
                    if data.shape != (18, count) or not np.isfinite(data).all():
                        raise ValueError("Wrong shape or nonfinite waveform samples")
                    row["waveform_spot_checks"].append({"source_file": record["name"],
                                                        "source_start_sec": window["source_start_sec"],
                                                        "sample_count_per_channel": count})
        except Exception as exc:
            for row, _ in requests:
                row["can_extract_clean_900s"] = row["pipeline_complete"] = False
                message = "EDF波形抽查读取失败：{}：{}".format(record["name"], exc)
                if message not in row["reasons"]:
                    row["reasons"].append(message)


def map_project(rows, records, project_audit, manifest):
    import mne

    if not project_audit.is_file():
        return {"source_fold_count": 0, "matched_fold_count": 0, "note": "No current project audit"}
    audit = json.loads(project_audit.read_text(encoding="utf-8"))
    selected = json.loads(manifest.read_text(encoding="utf-8"))["patient_folds"] if manifest.is_file() else {}
    source_map = {record["path"]: record for record in records}
    matched = 0
    for plan in audit["plans"]:
        with mne.io.read_raw_edf(plan["target_source_file"], preload=False, verbose="ERROR") as raw:
            start = raw.info["meas_date"].timestamp()
            duration = raw.n_times / float(raw.info["sfreq"])
        matches = [row for row in rows if row["patient_id"] == plan["patient_id"]
                   and row["onset_sec_in_file"] == plan["annotated_onset_sec"]
                   and row["source_path"] in source_map
                   and source_map[row["source_path"]].get("start_epoch") == start
                   and abs(source_map[row["source_path"]]["duration_sec"] - duration) < EPS]
        if len(matches) != 1:
            raise ValueError("Current fold has no unique full-source match: {} fold{}".format(
                plan["patient_id"], plan["fold_id"]))
        row = matches[0]
        row["project_source_fold_ids"].append(plan["fold_id"])
        row["in_current_training_manifest"] |= plan["fold_id"] in selected.get(str(plan["patient_id"]), [])
        row["project_previous_available_sec"] = plan["available_duration_sec"]
        matched += 1
    return {"source_fold_count": len(audit["plans"]), "matched_fold_count": matched,
            "currently_selected_count": sum(row["in_current_training_manifest"] for row in rows)}


def patient_summary(rows, records):
    result = []
    for case in sorted({row["case_id"] for row in rows}):
        group = [row for row in rows if row["case_id"] == case]
        result.append({
            "case_id": case, "edf_count": sum(record["case_id"] == case for record in records),
            "seizure_count": len(group),
            "time_complete_count": sum(row["time_complete"] is True for row in group),
            "clean_900s_count": sum(row["can_extract_clean_900s"] is True for row in group),
            "pipeline_complete_count": sum(row["pipeline_complete"] is True for row in group),
            "eligible_under_policy_count": sum(row["eligible_under_policy"] is True for row in group),
            "pending_annotation_count": sum(row["can_extract_clean_900s"] is None for row in group),
            "missing_recording_event_count": sum((row["missing_recording_sec"] or 0) > EPS for row in group),
            "ictal_contamination_event_count": sum((row["ictal_overlap_sec"] or 0) > EPS for row in group),
            "channel_problem_event_count": sum(bool(row["channel_issues"]) for row in group),
            "cluster_later_event_count": sum(not row["retained_under_cluster_first"] for row in group),
            "current_training_event_count": sum(row["in_current_training_manifest"] for row in group),
        })
    return [{key: value if key == "case_id" else int(value) for key, value in row.items()} for row in result]


def ntext(value):
    return "待核实" if value is None else "是" if value else "否"


def write_markdown(report, path):
    totals = report["totals"]
    lines = [
        "# CHB-MIT 全部发作的前期数据扫描", "",
        "原始目录：`{}`。扫描时间：{}。".format(report["source_root"], report["created_at"]), "",
        "覆盖 {} 个病例目录、{} 个 EDF、{} 次标注发作；同一 EDF 的多次发作分别检查。".format(
            totals["case_count"], totals["edf_count"], totals["seizure_count"]), "",
        "目标区间为 `[发作起点−1200秒, 发作起点−300秒)`，SPH=5分钟、SOP=15分钟。", "",
        "- 原始时间完整：实际EDF记录的并集覆盖完整900秒，保留真实文件间断档，不拼接抹平。",
        "- 纯前期可截取：时间完整、没有其他已标注发作、现有18双极通道可直接选取、目标标注和EDF有效。",
        "- 现有切窗可用：180个完整5秒窗口，每个窗口位于同一EDF，并满足上述要求。",
        "- 簇策略可保留：以实际可用前期EEG的交集形成连通簇，按已确认规则保留簇内首次发作。",
        "- 不额外引入发作后排除时长；本次没有改变训练名单、数组或启动训练。",
        "- 有效秒数按5秒窗口统计；真实记录缺口和更早发作时长按时间区间并集统计，口径不同。",
        "- 所有时间使用EDF记录时钟；编号为本报告按该病例发作时序从1开始，与项目fold编号不同。",
        "- 波形抽查每段来源的首、中、末窗口；本报告检查可提取性，不进行伪迹质量判读。", "",
        "患者12部分EDF使用参考导联，不能直接按当前双极通道名称选取；这不表示原始EEG完全不存在。"
        "本次仅标记导联不匹配，未自动重构导联。",
        "发作时间交叉核对每位患者的summary与`.seizures`二进制标注；文本SHA不一致时，额外核对官方SHA匹配副本。",
        "[官方数据说明](https://physionet.org/content/chbmit/1.0.0/)；[WFDB标注格式](https://wfdb.io/spec/annotation-files.html)。", "",
        "## 总体结果", "",
        "| 指标 | 次数 |", "| --- | ---: |",
        *["| {} | {} |".format(label, totals[key]) for key, label in [
            ("time_complete_count", "原始时间完整"), ("clean_900s_count", "纯前期可截取"),
            ("pipeline_complete_count", "现有5秒切窗可用"),
            ("eligible_under_policy_count", "按簇内首次策略可保留"),
            ("missing_recording_event_count", "涉及原始记录缺失"),
            ("ictal_contamination_event_count", "前期包含更早发作"),
            ("channel_problem_event_count", "涉及18通道或来源标注问题"),
            ("pending_annotation_count", "发作起点标注冲突，待核实"),
        ]], "", "原因可能同时存在，不可将各原因次数直接相加。", "",
        "## 按病例汇总", "",
        "| 病例 | EDF | 发作 | 时间完整 | 纯前期可截取 | 现有切窗可用 | 簇策略可保留 | 当前纳入 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["patients"]:
        lines.append("| {case_id} | {edf_count} | {seizure_count} | {time_complete_count} | {clean_900s_count} | {pipeline_complete_count} | {eligible_under_policy_count} | {current_training_event_count} |".format(**row))
    lines.extend(["", "## 当前项目复核", "",
                  "当前源清单匹配 {matched_fold_count}/{source_fold_count} 折，当前训练名单包含 {currently_selected_count} 次发作。".format(**report["project_mapping"]), ""])
    disagreements = [row for row in report["events"] if row["in_current_training_manifest"] and not row["eligible_under_policy"]]
    if disagreements:
        lines.append("完整原始标注下，以下已纳入发作需重新审核；本次只报告，不修改名单：")
        for row in disagreements:
            lines.append("- {}：{}；{}".format(row["event_id"], "；".join(row["reasons"]), row["policy_exclusion_reason"]))
    else:
        lines.append("当前已纳入发作均通过本次完整标注及簇策略检查。")
    lines.append("本次扫描的可保留发作不等于已经准备好训练；患者至少需要3次可用发作，且需另行准备对应数据与划分。")
    if report["inventory_issues"]:
        lines.extend(["", "## 来源检查事项", ""])
        for issue in report["inventory_issues"]:
            lines.append("- " + json.dumps(issue, ensure_ascii=False))
    conflicts = [row for row in report["events"] if row.get("annotation_conflict")]
    if conflicts:
        lines.extend(["", "## 发作标注冲突", ""])
        for row in conflicts:
            alternative = row["alternative_binary_timing"]
            lines.append("- {}：summary起点{}秒，目标区间[{}, {})秒；二进制起点{}秒，目标区间[{}, {})秒。"
                         "二进制方案时间完整={}，纯前期完整={}；本例暂标待核实。".format(
                             row["event_id"], row["onset_sec_in_file"], row["target_start_sec_in_file"], row["target_end_sec_in_file"],
                             row["binary_onset_sec_in_file"], alternative["target_start_sec_in_file"], alternative["target_end_sec_in_file"],
                             ntext(alternative["time_complete"]), ntext(alternative["can_extract_clean_900s"])))
    for patient in report["patients"]:
        case = patient["case_id"]
        lines.extend(["", "## " + case, "",
                      "| 发作序号 | EDF / 文件内序号 | 起始秒 | 时间完整 | 纯前期可截取 | 有效秒数 | 簇策略可保留 | 原因及缺口 |",
                      "| ---: | --- | ---: | --- | --- | ---: | --- | --- |"])
        for row in report["events"]:
            if row["case_id"] != case:
                continue
            explanation = "；".join(row["reasons"] + ([row["policy_exclusion_reason"]] if row["policy_exclusion_reason"] else [])) or "满足要求"
            for gap in row["missing_intervals"]:
                explanation += "；相对发作起点[{:g},{:g})秒无记录".format(gap["start_relative_sec"], gap["end_relative_sec"])
            for other in row["ictal_overlaps"]:
                explanation += "；其他发作{}位于[{:g},{:g})秒".format(other["event_id"], other["start_relative_sec"], other["end_relative_sec"])
            for issue in row["channel_issues"]:
                explanation += "；{}缺通道{}".format(issue["source_file"], ", ".join(issue["missing_channels"]))
            lines.append("| {} | {} / {} | {} | {} | {} | {} | {} | {} |".format(
                row["seizure_number"], row["source_file"], row["file_seizure_number"], row["onset_sec_in_file"],
                ntext(row["time_complete"]), ntext(row["can_extract_clean_900s"]),
                row["available_window_duration_sec"] if row["available_window_duration_sec"] is not None else "待核实",
                ntext(row["eligible_under_policy"]), explanation.replace("|", "/")))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--verified_summary_dir", type=Path,
                        help="Checksum-verified official summaries when local summary text differs")
    args = parser.parse_args(argv)
    args.source_root = args.source_root.resolve()
    if args.output_dir.exists():
        raise FileExistsError("Use a new output directory: " + str(args.output_dir))
    project_audit = ROOT / "experiments/CHB_sph300_sop900/data_preparation_audit.json"
    manifest = ROOT / "experiments/CHB_sph300_sop900/folds.json"
    guarded = [project_audit, manifest, ROOT / "EEG_utils/eeg_utils.py"]
    before = {str(path): digest(path) for path in guarded if path.is_file()}
    checksums = {}
    checksum_path = args.source_root / "SHA256SUMS.txt"
    if checksum_path.is_file():
        for line in checksum_path.read_text(encoding="utf-8").splitlines():
            sha, name = line.split(maxsplit=1)
            checksums[name.lstrip("*")] = sha
    records, events, inventory_issues = [], [], []
    folders = sorted(path for path in args.source_root.iterdir() if path.is_dir() and re.fullmatch(r"chb\d\d", path.name))
    for folder in folders:
        sources, seizures, issues = inventory_patient(folder, args.source_root, checksums, args.verified_summary_dir)
        records.extend(sources)
        events.extend(seizures)
        inventory_issues.extend(issues)
        print("{}: {} EDF, {} annotated seizures".format(folder.name, len(sources), len(seizures)), flush=True)
    expected_records_path = args.source_root / "RECORDS"
    if expected_records_path.is_file():
        expected_records = set(filter(None, expected_records_path.read_text().splitlines()))
        actual_records = {Path(row["path"]).relative_to(args.source_root).as_posix() for row in records}
        inventory_issues.extend({"file": name, "issue": "RECORDS lists missing EDF"} for name in sorted(expected_records - actual_records))
        inventory_issues.extend({"file": name, "issue": "EDF not listed in RECORDS"} for name in sorted(actual_records - expected_records))
    expected_seizure_path = args.source_root / "RECORDS-WITH-SEIZURES"
    if expected_seizure_path.is_file():
        expected_seizure_files = set(filter(None, expected_seizure_path.read_text().splitlines()))
        observed_seizure_files = {event["case_id"] + "/" + event["source_file"] for event in events}
        inventory_issues.extend({"file": name, "issue": "RECORDS-WITH-SEIZURES lists file without summary seizure; verify binary annotations"}
                                for name in sorted(expected_seizure_files - observed_seizure_files))
        inventory_issues.extend({"file": name, "issue": "Summary and binary seizure file absent from RECORDS-WITH-SEIZURES"}
                                for name in sorted(observed_seizure_files - expected_seizure_files))
    rows = [audit_event(event, [record for record in records if record["case_id"] == event["case_id"]],
                        [other for other in events if other["case_id"] == event["case_id"]]) for event in events]
    print("Reading representative positive waveform windows...", flush=True)
    spot_check_payload(rows, records)
    mark_clusters(rows)
    mapping = map_project(rows, records, project_audit, manifest)
    summaries = patient_summary(rows, records)
    totals = {key: sum(row[key] for row in summaries) for key in summaries[0] if key != "case_id"}
    totals["case_count"] = len(summaries)
    totals["waveform_spot_check_count"] = sum(len(row["waveform_spot_checks"]) for row in rows)
    for row in rows:
        row["valid_input_segments_relative_sec"] = [[start - row["onset_epoch"], end - row["onset_epoch"]]
                                                     for start, end in row.pop("_valid_segments")]
        row["valid_input_windows"] = row.pop("_valid_windows")
    totals["unusable_under_current_input_rules_count"] = sum(row["can_extract_clean_900s"] is False for row in rows)
    totals["currently_selected_needing_review_count"] = sum(
        row["in_current_training_manifest"] and row["eligible_under_policy"] is not True for row in rows)
    totals["cases_with_at_least_three_eligible_events"] = sum(row["eligible_under_policy_count"] >= 3 for row in summaries)
    report = {
        "source_root": str(args.source_root.resolve()), "created_at": datetime.now().astimezone().isoformat(),
        "protocol": {"sph_sec": 300, "sop_sec": 900, "window_sec": 5, "step_sec": 5,
                     "target_interval": "[onset-1200, onset-300)", "required_channels": CHANNELS,
                     "clock": "EDF measurement clock; not converted to local timezone",
                     "cluster_policy": "first event of connected components sharing actual clean input EEG",
                     "postictal_exclusion": "No additional duration imposed",
                     "waveform_verification": "first/middle/last complete 5-second clip per event/source; finite samples and shape",
                     "training_changes": False},
        "totals": totals, "patients": summaries, "events": rows, "edf_inventory": records,
        "inventory_issues": inventory_issues, "project_mapping": mapping,
        "source_scanner": {**identity(Path(__file__)), "sha256": digest(Path(__file__))},
        "project_inputs_unchanged": all(digest(path) == sha for path, sha in before.items()),
        "project_input_sha256": before,
    }
    if not report["project_inputs_unchanged"]:
        raise RuntimeError("Project configuration changed during scan")
    args.output_dir.mkdir(parents=True)
    for row in rows:
        verification = row["annotation_verification"]
        if "official_copy" in verification:
            original = Path(verification["official_copy"]["path"])
            target = args.output_dir / "official_summaries" / original.name
            target.parent.mkdir(exist_ok=True)
            if not target.is_file():
                shutil.copy2(original, target)
            verification["official_copy"] = identity(target)
    (args.output_dir / "scan.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_markdown(report, args.output_dir / "CHB_PREICTAL_SCAN.md")
    print(json.dumps({"totals": totals, "project_mapping": mapping, "inventory_issue_count": len(inventory_issues),
                      "output_dir": str(args.output_dir.resolve())}), flush=True)


if __name__ == "__main__":
    main()
