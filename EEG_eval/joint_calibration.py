"""Joint alarm calibration from held-out inner seizure predictions."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import numpy as np

from EEG_eval.prediction_protocol import (
    generate_alarm_events, interictal_duration_sec, interval_union_duration,
    preictal_alarm_hits, prepare_segments, required_alarm_samples,
)


THRESHOLD_ORDER = (0.5, 0.4, 0.3, 0.2, 0.1, 0.6, 0.7, 0.8, 0.9)
PERSISTENCE_SECONDS = (20, 25, 30, 35, 40, 45, 50)
ANCHOR_THRESHOLD, ANCHOR_PERSISTENCE = THRESHOLD_ORDER[0], PERSISTENCE_SECONDS[0]
SCORE_SHIFTS = (0.02, 0.05)
CANDIDATES = tuple((t, p) for p in PERSISTENCE_SECONDS for t in THRESHOLD_ORDER)


def joint_protocol_metadata(protocol, *, scope="outer_fold_group"):
    metadata = protocol.metadata()
    for key in ("persistence_sec", "th_min", "th_max", "th_step"):
        del metadata[key]
    return {
        **metadata,
        "protocol_version": "causal-interictal-v4-pooled-joint-calibration",
        "calibration_scope": scope,
        "threshold_candidates": list(THRESHOLD_ORDER),
        "persistence_candidates_sec": list(PERSISTENCE_SECONDS),
        "initial_threshold": ANCHOR_THRESHOLD,
        "initial_persistence_sec": ANCHOR_PERSISTENCE,
        "score_stress_magnitudes": list(SCORE_SHIFTS),
        "interictal_stress_fewer_windows": 1,
        "fallback_order": "FPR limit first; among feasible, hits then FPR; otherwise FPR then hits",
        "tie_order": "interictal stress feasibility, retained hits and stress FPR, stable neighbors, threshold distance, middle tied duration",
    }


def alarm_metric_priority(sensitivity, fpr, limit):
    """Larger tuples are preferred in both candidate and epoch comparisons."""
    if fpr <= limit:
        return (1, sensitivity, -fpr)
    return (0, -fpr, sensitivity)


def _run_bounds(scores, threshold):
    return np.flatnonzero(np.diff(scores > threshold, prepend=False, append=False))


def _longest_run(scores, threshold):
    edges = _run_bounds(scores, threshold)
    return int((edges[1::2] - edges[::2]).max(initial=0))


class _PhaseScores:
    """Index supra-threshold runs once per threshold/shift, keeping gaps intact."""

    def __init__(self, segments):
        self.segments = segments
        flat, ids = [], []
        for index, (_, scores) in enumerate(segments):
            flat.append(np.r_[scores, -np.inf])
            ids.append(np.full(len(scores) + 1, index, dtype=int))
        self.flat = np.concatenate(flat) if flat else np.empty(0)
        self.ids = np.concatenate(ids) if ids else np.empty(0, dtype=int)
        self.runs = {}

    def events(self, threshold, protocol, step, windows, shifted, simulated, pair):
        key = (threshold, shifted)
        if key not in self.runs:
            flat = np.clip(self.flat + shifted, 0, 1) if shifted else self.flat
            edges = _run_bounds(flat, threshold)
            self.runs[key] = (self.ids[edges[::2]], edges[1::2] - edges[::2])
        indices, lengths = self.runs[key]
        for index in np.unique(indices[lengths >= windows]):
            segment, scores = self.segments[index]
            if shifted:
                scores = np.clip(scores + shifted, 0, 1)
            simulated.add(pair)
            for event in generate_alarm_events(
                scores, threshold, segment["window_end_sec"], step, protocol, required_samples=windows
            ):
                yield segment, event["time_sec"]


@dataclass(frozen=True)
class JointCalibration:
    threshold: float
    persistence_second: int
    hit_count: int
    false_alarm_count: int
    interictal_duration_hour: float
    fpr_limit_met: bool
    one_false_alarm_exceeds_limit: bool
    by_fold: tuple
    stress: dict
    stable_neighbor_count: int
    simulated_candidate_count: int
    pruned_candidate_count: int

    @property
    def sensitivity(self):
        return self.hit_count / len(self.by_fold)

    @property
    def fpr_per_hour(self):
        return self.false_alarm_count / self.interictal_duration_hour

    def metadata(self):
        return {
            "threshold": self.threshold,
            "persistence_second": self.persistence_second,
            "validation_event_sensitivity": self.sensitivity,
            "validation_hit_count": self.hit_count,
            "validation_fold_metrics": list(self.by_fold),
            "validation_false_alarm_count": self.false_alarm_count,
            "validation_interictal_duration_hour": self.interictal_duration_hour,
            "validation_fpr_per_hour": self.fpr_per_hour,
            "validation_fpr_limit_met": self.fpr_limit_met,
            "validation_one_false_alarm_exceeds_limit": self.one_false_alarm_exceeds_limit,
            "calibration_early_stopped": False,
            "calibration_stress": self.stress,
            "calibration_stable_neighbor_count": self.stable_neighbor_count,
            "calibration_simulated_candidate_count": self.simulated_candidate_count,
            "calibration_pruned_candidate_count": self.pruned_candidate_count,
        }


def select_validation_alarm_parameters(probability, timeline, protocol):
    """Use the shared ranking on one inner fold for training diagnostics."""
    return select_pooled_alarm_parameters(((probability, timeline),), protocol)


def select_pooled_alarm_parameters(validation_folds, protocol):
    """Select one pair from distinct inner folds of a patient's outer-fold group."""
    phases, fold_ids, fold_hours, steps = [], [], [], []
    intervals = defaultdict(list)
    identity = None
    for index, (probability, timeline) in enumerate(validation_folds):
        fold_id = timeline.get("outer_fold_id", index)
        current_identity = (timeline.get("dataset"), timeline.get("patient_id"))
        if fold_id in fold_ids or (identity is not None and current_identity != identity):
            raise ValueError("Calibration requires distinct inner folds of one patient and dataset")
        identity = current_identity
        step = timeline["step_sec"]
        if not math.isfinite(step) or step <= 0:
            raise ValueError("Joint calibration requires a positive window step")
        steps.append(step)
        fold_ids.append(fold_id)
        fold_hours.append(interictal_duration_sec(timeline) / 3600)
        prepared = prepare_segments(probability, timeline, protocol.moving_average_length)
        inter = [(segment, scores) for segment, scores in prepared if segment["phase"] == "interictal"]
        pre = [(segment, scores) for segment, scores in prepared if segment["phase"] == "preictal"]
        if not pre:
            raise ValueError("Calibration requires a preictal segment in every inner fold")
        phases.append((_PhaseScores(inter), _PhaseScores(pre)))
        for segment, _ in inter:
            intervals[segment["record_id"]].extend(zip(segment["window_start_sec"], segment["window_end_sec"]))

    hours = sum(interval_union_duration(ranges) for ranges in intervals.values()) / 3600
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Joint calibration requires positive interictal monitoring duration")
    limit = protocol.max_fpr_per_hour
    simulated = set()
    protocols = {p: replace(protocol, persistence_sec=p) for p in PERSISTENCE_SECONDS}
    windows = {(i, p): required_alarm_samples(p, step)
               for i, step in enumerate(steps) for p in PERSISTENCE_SECONDS}

    def hit(i, pair, shift=0):
        t, p = pair
        cfg = protocols[p]
        events = phases[i][1].events(t, cfg, steps[i], windows[i, p], shift, simulated, pair)
        return any(preictal_alarm_hits(time, float(segment["seizure_onset_sec"]), cfg)
                   for segment, time in events)

    def false_alarms(i, pair, shift=0, fewer=0):
        t, p = pair
        events = phases[i][0].events(
            t, protocols[p], steps[i], max(1, windows[i, p] - fewer), shift, simulated, pair
        )
        return {(segment["record_id"], time) for segment, time in events}

    index_set = range(len(fold_ids))
    original = {}
    for pair in CANDIDATES:
        hits = tuple(hit(i, pair) for i in index_set)
        false_by_fold = tuple(false_alarms(i, pair) for i in index_set)
        unique_count = len(set().union(*false_by_fold))
        original[pair] = (hits, false_by_fold, unique_count)
    pruned_count = len(CANDIDATES) - len(simulated)

    def nominal_priority(pair):
        hits, _, false_count = original[pair]
        return alarm_metric_priority(sum(hits), false_count / hours, limit)

    best_nominal = max(map(nominal_priority, CANDIDATES))
    tied = [pair for pair in CANDIDATES if nominal_priority(pair) == best_nominal]

    def neighbors(pair):
        t, p = pair
        adjacent = ((round(t - 0.1, 1), p), (round(t + 0.1, 1), p), (t, p - 5), (t, p + 5))
        return sum(candidate in original and original[candidate][2] / hours <= limit
                   and sum(original[candidate][0]) >= sum(original[pair][0]) for candidate in adjacent)

    @lru_cache(None)
    def pressure(pair):
        hit_sets = [{i for i in index_set if original[pair][0][i] and hit(i, pair, -delta)}
                    for delta in SCORE_SHIFTS]
        negative_tests = (("score_up_0.02", 0.02, 0), ("score_up_0.05", 0.05, 0), ("one_fewer_window", 0, 1))
        false_cases = {name: tuple(false_alarms(i, pair, shift, fewer) for i in index_set)
                       for name, shift, fewer in negative_tests}
        fpr = {name: len(set().union(*cases)) / hours for name, cases in false_cases.items()}
        return {
            "retained_hits_by_drop": dict(zip(("0.02", "0.05"), map(len, hit_sets))),
            "retained_hits_both_drops": len(set.intersection(*hit_sets)),
            "interictal_fpr_per_hour_by_test": fpr,
            "false_alarms_by_fold": {name: [len(items) for items in cases] for name, cases in false_cases.items()},
            "max_interictal_fpr_per_hour": max(fpr.values()),
            "interictal_limit_met": max(fpr.values()) <= limit,
        }

    def tie_priority(pair):
        score = pressure(pair)
        retained = (score["retained_hits_both_drops"], sum(score["retained_hits_by_drop"].values()))
        risk = -score["max_interictal_fpr_per_hour"]
        primary = (1, *retained, risk) if score["interictal_limit_met"] else (0, risk, *retained)
        t, p = pair
        return (*primary, neighbors(pair), -abs(round(t * 10) - 5), -THRESHOLD_ORDER.index(t))

    best = tied[0]
    if len(tied) > 1:
        scores = {pair: tie_priority(pair) for pair in tied}
        best_score = max(scores.values())
        equally_stable = [pair for pair in tied if scores[pair] == best_score]
        # The tie group has a common threshold and is ordered by duration.
        best = equally_stable[len(equally_stable) // 2]
    hits, false_by_fold, false_count = original[best]
    by_fold = tuple({
        "fold_id": fold_ids[i], "event_hit": int(hits[i]),
        "false_alarm_count": len(false_by_fold[i]), "interictal_duration_hour": fold_hours[i],
    } for i in index_set)
    return JointCalibration(*best, sum(hits), false_count, hours, false_count / hours <= limit, 1 / hours > limit,
                            by_fold, pressure(best) if len(tied) > 1 else None, neighbors(best),
                            len(simulated), pruned_count)
