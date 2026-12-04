"""Test dataset loader for seizure prediction evaluation.

Provides PyTorch Dataset classes for model evaluation:
- SeizureDataset_Test: Loads test data with preictal and interictal samples
- Support for nested cross-validation outer fold testing
- Memory-mapped array loading for efficient inference
- Automatic shape normalization to N×1×C×T format
- Welch power spectral density feature computation
- Handles both single-branch and dual-branch architectures

The test loader preserves temporal order and provides complete fold
coverage for unbiased performance evaluation.
"""

from __future__ import print_function
import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
from pathlib import Path
from EEG_utils.eeg_utils import GetDataPath, GetDataType
from EEG_eval.data_configuration import data_folder_name
from EEG_dataset.array_paths import ordered_array_path, raw_array_path, stft_array_path
from EEG_dataset.welch_features import load_eeg_array


def _ensure_n1ct(x):
    if x.ndim == 3:
        return x[:, np.newaxis, :, :]
    if x.ndim == 4:
        if x.shape[1] == 1:
            return x
        if x.shape[-1] == 1:
            return np.transpose(x, (0, 3, 1, 2))
        return x
    raise ValueError("Unsupported data shape {}, expected 3D/4D tensor".format(x.shape))


def _load_stft_with_fallback(base, phase, idx):
    """Preserve file priority and support immutable source-array references."""
    return np.load(stft_array_path(base, phase, idx)).astype(np.float32)


class testDataset(Dataset):
    def __init__(self, dataset_name="XUANWU", i=0, using_ictal=1, patient_id=None, patient_name=None,
                 ch_num=1, target_preictal_interval=15, step_preictal=5, use_offline_stft=0, sph_second=None,
                 use_cached_welch=False, input_files=None, interictal_source="legacy"):
        data, label = [], []
        self.data_path = GetDataPath(dataset_name)
        self.data_type = GetDataType(dataset_name)
        self.patient_id = patient_id
        self.seizure_id = i
        self.patient_name = patient_name
        self.ch_num = ch_num
        self.target_preictal_interval = target_preictal_interval
        self.step_preictal = step_preictal
        self.sph_second = sph_second
        self.use_offline_stft = bool(use_offline_stft)
        self.interictal_source = interictal_source
        if self.use_offline_stft and use_cached_welch:
            raise ValueError("Select one frequency representation: STFT or Welch")

        base = os.path.join(self.data_path, self.patient_name, data_folder_name(
            self.target_preictal_interval, self.step_preictal, self.ch_num, self.sph_second
        ))
        self.array_base = Path(base)

        if interictal_source == "val_interictal" and input_files is None:
            input_files = {}
            for phase, stem in (("preictal", "preictal"), ("interictal", "val_interictal")):
                input_files[phase] = {"path": ordered_array_path(base, stem, i)}
                if self.use_offline_stft:
                    input_files[phase + "_stft"] = {"path": ordered_array_path(base, stem, i, stft=True)}

        if input_files is not None and using_ictal:
            raise ValueError("Ordered evaluation inputs contain only interictal and preictal data")

        def raw_path(phase):
            return input_files[phase]["path"] if input_files is not None else raw_array_path(base, phase, i)

        def load_stft(phase):
            if input_files is None:
                return _load_stft_with_fallback(base, phase, i)
            return np.load(input_files[phase + "_stft"]["path"], allow_pickle=False).astype(np.float32, copy=False)

        preIctal, preictal_welch = load_eeg_array(raw_path("preictal"), cache_welch=use_cached_welch)
        interIctal, interictal_welch = load_eeg_array(raw_path("interictal"), cache_welch=use_cached_welch)
        self.ictal_length = 0
        if input_files is None:
            Ictal, ictal_welch = load_eeg_array(raw_path("ictal"), cache_welch=use_cached_welch and using_ictal == 1)
            self.ictal_length = Ictal.shape[0]
        else:
            for phase, eeg in (("interictal", interIctal), ("preictal", preIctal)):
                expected = (180, ch_num, 1280) if phase == "interictal" else (len(eeg), ch_num, 1280)
                if eeg.shape != expected:
                    raise ValueError(f"{raw_path(phase)} has EEG shape {eeg.shape}; expected {expected}")

        if self.use_offline_stft:
            preIctal_stft = load_stft("preictal")
            interIctal_stft = load_stft("interictal")
            if input_files is None:
                Ictal_stft = load_stft("ictal")
            else:
                for phase, eeg, stft in (("interictal", interIctal, interIctal_stft),
                                         ("preictal", preIctal, preIctal_stft)):
                    expected = (len(eeg), ch_num, 114, 9)
                    if stft.shape != expected:
                        path = input_files[phase + "_stft"]["path"]
                        raise ValueError(f"{path} has STFT shape {stft.shape}; expected {expected}")

        self.preictal_length = preIctal.shape[0]
        self.interictal_length = interIctal.shape[0]

        if using_ictal == 1 and self.ictal_length:
            preIctal = np.concatenate((preIctal, Ictal), 0)
            if self.use_offline_stft:
                preIctal_stft = np.concatenate((preIctal_stft, Ictal_stft), 0)
            if use_cached_welch:
                preictal_welch = np.concatenate((preictal_welch, ictal_welch), 0)

        data.append(interIctal)
        data.append(preIctal)
        label.append(np.zeros((interIctal.shape[0], 1)))
        label.append(np.ones((preIctal.shape[0], 1)))

        data, label = np.concatenate(data, 0), np.concatenate(label, 0)
        data = _ensure_n1ct(data).astype('float32')
        label = label.astype('int64')

        self.x_data = torch.from_numpy(data)
        self.y_data = torch.from_numpy(label)

        self.x_stft = None
        self.x_welch = None
        if self.use_offline_stft:
            stft_data = np.concatenate((interIctal_stft, preIctal_stft), 0).astype('float32')
            self.x_stft = torch.from_numpy(stft_data)
        if use_cached_welch:
            self.x_welch = torch.from_numpy(np.concatenate((interictal_welch, preictal_welch), 0))

        self.len = data.shape[0]

    def __getitem__(self, index):
        if self.x_welch is not None:
            return (self.x_data[index], self.x_welch[index]), self.y_data[index]
        if self.use_offline_stft and self.x_stft is not None:
            return (self.x_data[index], self.x_stft[index]), self.y_data[index]
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len

