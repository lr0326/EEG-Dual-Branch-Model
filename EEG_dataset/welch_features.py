"""Prepare and persist LMA_EEGNet's log-Welch features alongside raw arrays."""

import errno
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from EEG_eval.prediction_protocol import file_identity, json_digest


WELCH_SAMPLE_RATE = 256
WELCH_NFFT = 256
WELCH_FEATURE_SPEC = {"version": 1, "sample_rate": WELCH_SAMPLE_RATE, "n_fft": WELCH_NFFT}
WELCH_CACHE_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "welch_cache"


def _windows_by_channel(raw):
    if raw.ndim == 4 and raw.shape[1] == 1:
        raw = raw[:, 0]
    elif raw.ndim == 4 and raw.shape[-1] == 1:
        raw = raw[..., 0]
    if raw.ndim != 3:
        raise ValueError("Welch input must contain [window, channel, sample] EEG")
    return raw


def compute_log_welch(raw, *, sample_rate=WELCH_SAMPLE_RATE, n_fft=WELCH_NFFT):
    """Compute the original LMA feature in batches from float32 EEG in microvolts."""
    from scipy.signal import welch

    raw = _windows_by_channel(raw)
    features = np.empty((*raw.shape[:2], n_fft // 2 + 1), dtype=np.float32)
    if len(raw) and raw.shape[-1] < n_fft:
        raise ValueError("EEG windows must contain at least {} samples for Welch".format(n_fft))
    for first in range(0, len(raw), 64):
        windows = raw[first:first + 64]
        _, psd = welch(windows, fs=sample_rate, nperseg=n_fft, axis=-1)
        features[first:first + len(windows)] = np.log(psd.astype(np.float32, copy=False) + 1e-6)
    return features


def _read_cache(path, shape):
    try:
        features = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    if features.shape != shape or features.dtype != np.float32:
        return None
    return features


def _lock_cache_file(lock):
    if os.name == "nt":
        import msvcrt

        # LK_LOCK retries for ten seconds at a time. Large HH arrays can take longer.
        while True:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
                return
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
    else:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)


def _cached_log_welch(raw, source):
    shape = (*_windows_by_channel(raw).shape[:2], WELCH_NFFT // 2 + 1)
    key = json_digest({"source": source, "welch": WELCH_FEATURE_SPEC})
    cache_path = WELCH_CACHE_DIR / (key + ".npy")
    features = _read_cache(cache_path, shape)
    if features is not None:
        return features

    WELCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with cache_path.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0)
        _lock_cache_file(lock)
        features = _read_cache(cache_path, shape)
        if features is not None:
            return features
        print("Preparing Welch features for {} ({} windows)".format(source["path"], len(raw)), flush=True)
        features = compute_log_welch(raw)
        if file_identity(source["path"]) != source:
            raise ValueError("EEG array changed while preparing Welch features: " + source["path"])
        with TemporaryDirectory(dir=WELCH_CACHE_DIR) as temporary:
            staged = Path(temporary) / cache_path.name
            np.save(staged, features, allow_pickle=False)
            staged.replace(cache_path)
    return features


def load_eeg_array(path, *, cache_welch=False):
    """Preserve raw loader layout and units, optionally loading paired Welch rows."""
    source = file_identity(path) if cache_welch else None
    raw = np.load(path, allow_pickle=False).astype(np.float32) * 1e6
    if raw.ndim == 3 and raw.shape[1] > raw.shape[2]:
        raw = raw.transpose(0, 2, 1)
    if not cache_welch:
        return raw, None
    if file_identity(path) != source:
        raise ValueError("EEG array changed while loading raw windows: " + str(path))
    return raw, _cached_log_welch(raw, source)
