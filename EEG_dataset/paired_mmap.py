"""Read paired EEG/STFT one window at a time from memory-mapped arrays."""

from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from EEG_dataset.array_paths import (
    ordered_array_path, raw_array_path, stft_array_path, validate_ordered_eeg, validate_ordered_stft,
)
from EEG_eval.data_configuration import data_folder_name
from EEG_utils.eeg_utils import GetDataPath


class PairedMmapDataset(Dataset):
    def __init__(self, dataset_name, fold_ids, patient_id, patient_name, ch_num,
                 target_preictal_interval=15, step_preictal=5, sph_second=300, training=False,
                 interictal_source="legacy"):
        self.patient_id, self.patient_name = patient_id, patient_name
        self.ch_num = int(ch_num)
        self.target_preictal_interval = target_preictal_interval
        self.step_preictal, self.sph_second = step_preictal, sph_second
        self.use_offline_stft = True
        self.interictal_source = interictal_source
        self.data_path = GetDataPath(dataset_name)
        fold_ids = list(fold_ids)
        if not fold_ids or (not training and len(fold_ids) != 1):
            raise ValueError("Training needs folds; validation needs exactly one fold")
        self.seizure_id = fold_ids[0] if len(fold_ids) == 1 else None
        self.array_base = Path(self.data_path) / patient_name / data_folder_name(
            target_preictal_interval, step_preictal, self.ch_num, sph_second)
        base = self.array_base
        self.blocks, self.ends, labels = [], [], []
        self.preictal_length, self.interictal_length, total = 0, 0, 0
        ordered = interictal_source == "val_interictal"
        negative = "val_interictal" if ordered else "interictal"
        phases = ("preictal", negative) if training else (negative, "preictal")
        for fold in fold_ids:
            for phase in phases:
                raw_path = ordered_array_path(base, phase, fold) if ordered else raw_array_path(base, phase, fold)
                stft_path = (ordered_array_path(base, phase, fold, stft=True) if ordered
                             else stft_array_path(base, phase, fold))
                raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
                stft = np.load(stft_path, mmap_mode="r", allow_pickle=False)
                if ordered:
                    validate_ordered_eeg(raw, self.ch_num, phase, raw_path)
                    validate_ordered_stft(stft, len(raw), self.ch_num, stft_path)
                elif len(raw) != len(stft):
                    raise ValueError(f"Raw/STFT row counts differ for {raw_path} and {stft_path}")
                size = len(raw)
                if phase == "preictal":
                    self.preictal_length += size
                else:
                    self.interictal_length += size
                if not size:
                    continue
                label = int(phase == "preictal")
                self.blocks.append((raw, stft, total))
                total += size
                self.ends.append(total)
                labels.append(torch.full((size, 1), label, dtype=torch.long))
        self.y_data = torch.cat(labels) if labels else torch.empty((0, 1), dtype=torch.long)
        self.len = total
        if ordered:
            split = "Training" if training else "Validation"
            print(f"{split} folds {fold_ids}: {self.preictal_length} preictal, "
                  f"{self.interictal_length} val_interictal windows (paired STFT)", flush=True)

    def __len__(self):
        return self.len

    def close(self):
        """Release mapped file handles explicitly, including on Windows."""
        for raw, stft, _ in self.blocks:
            for array in (raw, stft):
                mapping = getattr(array, "_mmap", None)
                if mapping is not None and not mapping.closed:
                    mapping.close()
        self.blocks.clear()

    def __getitem__(self, index):
        index = int(index)
        if index < 0:
            index += self.len
        if not 0 <= index < self.len:
            raise IndexError(index)
        raw_array, stft_array, start = self.blocks[bisect_right(self.ends, index)]
        raw = np.array(raw_array[index - start], dtype=np.float32, copy=True)
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        elif raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw[..., 0]
        if raw.ndim != 2:
            raise ValueError("Expected a two-dimensional EEG window")
        if raw.shape[0] != self.ch_num and raw.shape[1] == self.ch_num:
            raw = raw.T
        if raw.shape[0] != self.ch_num:
            raise ValueError("Saved EEG channels do not match the selected patient")
        raw = np.ascontiguousarray(raw * np.float32(1e6))
        stft = np.array(stft_array[index - start], dtype=np.float32, copy=True)
        if stft.ndim == 4 and stft.shape[0] == 1:
            stft = stft[0]
        if stft.ndim != 3 or stft.shape[0] != self.ch_num:
            raise ValueError("Expected a matching [C,F,S] STFT window")
        return (torch.from_numpy(raw).unsqueeze(0), torch.from_numpy(stft)), self.y_data[index]
