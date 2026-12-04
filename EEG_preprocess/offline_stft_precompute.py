# -*- coding: utf-8 -*-
"""Offline STFT precompute for seizure npy data.

This file is intended to be a drop-in replacement and defaults to a
CHB-style pipeline that matches EEG_preprocess/chb_stft.py logic:
1) notch 117-123 Hz
2) notch 57-63 Hz
3) high-pass 1 Hz
4) spectrogram (n_fft=256, overlap=128)
5) remove DC + notch bands from frequency bins
6) log-power min-max normalization

Outputs (saved next to raw npy):
- preictal_stft{idx}.npy
- interictal_stft{idx}.npy
- ictal_stft{idx}.npy

Saved STFT layout is [N, C, F, T].
"""

import argparse
import os
import re
import sys
from typing import Iterable

import numpy as np
from scipy import signal
from scipy.signal import butter, lfilter


# Make imports work regardless of current working directory.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from EEG_utils.eeg_utils import GetDataPath, GetPatientList


def ensure_bct(x: np.ndarray) -> np.ndarray:
    """Normalize raw EEG to [N, C, T]."""
    if x.ndim != 3:
        raise ValueError("Expected 3D array [N,*,*], got {}".format(x.shape))
    # Common saved format in this project is [N, T, C].
    if x.shape[1] > x.shape[2]:
        x = x.transpose(0, 2, 1)
    return x.astype(np.float32, copy=False)


def butter_bandstop_filter(data: np.ndarray, lowcut: float, highcut: float, fs: int, order: int) -> np.ndarray:
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="bandstop")
    return lfilter(b, a, data, axis=-1)


def butter_highpass_filter(data: np.ndarray, cutoff: float, fs: int, order: int = 5) -> np.ndarray:
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return lfilter(b, a, data, axis=-1)


def compute_stft_batch_chb_style(
    x_bct: np.ndarray,
    fs: int = 256,
    n_fft: int = 256,
    noverlap: int = 128,
    eps: float = 1e-12,
) -> np.ndarray:
    """CHB-style STFT pipeline, output [N, C, F, T]."""
    n, c, _ = x_bct.shape
    out_list = []

    for i in range(n):
        y = x_bct[i]  # [C, T]

        # Match chb_stft.py filtering logic.
        y = butter_bandstop_filter(y, 117, 123, fs, order=6)
        y = butter_bandstop_filter(y, 57, 63, fs, order=6)
        y = butter_highpass_filter(y, 1, fs, order=6)

        # Spectrogram along time axis, vectorized over channels.
        _, _, pxx = signal.spectrogram(
            y,
            fs=fs,
            nperseg=n_fft,
            noverlap=noverlap,
            nfft=n_fft,
            return_onesided=True,
            axis=-1,
            mode="psd",
        )
        # pxx: [C, F(=129), T]

        # Remove DC + filtered bands to match chb_stft.py frequency selection.
        pxx = np.concatenate(
            [
                pxx[:, 1:57, :],
                pxx[:, 64:117, :],
                pxx[:, 124:, :],
            ],
            axis=1,
        )  # [C, 114, T]

        # Log-power min-max normalization per sample.
        log_pxx = 10.0 * np.log10(np.maximum(pxx, eps))
        min_v = float(log_pxx.min())
        ptp_v = float(np.ptp(log_pxx))
        if ptp_v <= eps:
            stft = np.zeros_like(log_pxx, dtype=np.float32)
        else:
            stft = ((log_pxx - min_v) / ptp_v).astype(np.float32)

        out_list.append(stft)

    return np.stack(out_list, axis=0)  # [N, C, 114, T]


def compute_stft_batch_plain(x_bct: np.ndarray, n_fft: int, noverlap: int, fs: int) -> np.ndarray:
    """Plain spectrogram fallback, output [N, C, F, T]."""
    n, c, _ = x_bct.shape
    out_list = []
    for i in range(n):
        _, _, sxx = signal.spectrogram(
            x_bct[i],
            fs=fs,
            nperseg=n_fft,
            noverlap=noverlap,
            nfft=n_fft,
            return_onesided=True,
            axis=-1,
            mode="psd",
        )
        out_list.append(sxx.astype(np.float32, copy=False))
    return np.stack(out_list, axis=0)


def iter_indices(folder: str, prefix: str) -> Iterable[int]:
    pat = re.compile(r"^{}(\d+)\.npy$".format(prefix))
    for name in os.listdir(folder):
        m = pat.match(name)
        if m:
            yield int(m.group(1))


def run_one(
    base_folder: str,
    idx: int,
    fs: int,
    n_fft: int,
    noverlap: int,
    pipeline: str,
    overwrite: bool,
) -> None:
    pairs = (
        ("preictal{}.npy".format(idx), "preictal_stft{}.npy".format(idx)),
        ("interictal{}.npy".format(idx), "interictal_stft{}.npy".format(idx)),
        ("ictal{}.npy".format(idx), "ictal_stft{}.npy".format(idx)),
    )

    for raw_name, out_name in pairs:
        raw_path = os.path.join(base_folder, raw_name)
        out_path = os.path.join(base_folder, out_name)

        if not os.path.exists(raw_path):
            continue
        if (not overwrite) and os.path.exists(out_path):
            continue

        raw = ensure_bct(np.load(raw_path))

        if pipeline == "chb_style":
            stft = compute_stft_batch_chb_style(
                raw,
                fs=fs,
                n_fft=n_fft,
                noverlap=noverlap,
            )
        else:
            stft = compute_stft_batch_plain(
                raw,
                n_fft=n_fft,
                noverlap=noverlap,
                fs=fs,
            )

        np.save(out_path, stft)
        print("saved: {} {}".format(out_path, stft.shape))


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline STFT precompute for seizure npy data")
    parser.add_argument("--dataset_name", type=str, default="HH", help="HH or CHB")
    parser.add_argument("--patient_id", type=str, default="all", help="patient id or 'all'")
    parser.add_argument("--target_preictal_interval", type=int, default=15)
    parser.add_argument("--step_preictal", type=int, default=5)
    parser.add_argument("--ch_num", type=int, default=0, help="if 0, derive channels by dataset/patient")
    parser.add_argument("--fs", type=int, default=256)
    parser.add_argument("--n_fft", type=int, default=256)
    parser.add_argument("--noverlap", type=int, default=128)
    parser.add_argument("--pipeline", type=str, default="chb_style", choices=["chb_style", "plain"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    patient_map = GetPatientList(args.dataset_name)
    data_root = GetDataPath(args.dataset_name)

    if args.patient_id == "all":
        patient_ids = sorted(patient_map.keys(), key=int)
    else:
        patient_ids = [str(args.patient_id)]

    from EEG_utils.eeg_utils import GetInputChannel

    for pid in patient_ids:
        pname = patient_map[pid]
        ch_num = args.ch_num
        if args.dataset_name == "HH" and ch_num == 0:
            ch_num = GetInputChannel("HH", int(pid), 0)
        if args.dataset_name == "CHB" and ch_num == 0:
            ch_num = 18

        folder = os.path.join(
            data_root,
            pname,
            "{}min_{}step_{}ch".format(args.target_preictal_interval, args.step_preictal, ch_num),
        )
        if not os.path.isdir(folder):
            print("skip (not found): {}".format(folder))
            continue

        idxs = sorted(set(iter_indices(folder, "preictal")))
        if not idxs:
            print("skip (no preictal*.npy): {}".format(folder))
            continue

        print("patient {} {}: {}".format(pid, pname, folder))
        for idx in idxs:
            run_one(
                base_folder=folder,
                idx=idx,
                fs=args.fs,
                n_fft=args.n_fft,
                noverlap=args.noverlap,
                pipeline=args.pipeline,
                overwrite=args.overwrite,
            )


if __name__ == "__main__":
    main()

