"""Training dataset loader with multi-fold cross-validation support.

Provides PyTorch Dataset classes for seizure prediction training:
- SeizureDataset: Loads paired raw EEG and STFT arrays
- Support for nested cross-validation (outer + inner folds)
- Preictal and interictal sample loading
- Memory-efficient array concatenation with dtype fallback
- Welch power spectral density feature computation
- Automatic data validation and shape verification

The dataset loader handles both single-branch (EEG-only or STFT-only) and
dual-branch (EEG+STFT) model architectures.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
import glob
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(project_root)
from EEG_utils.eeg_utils import GetDataPath, GetDataType
from EEG_eval.data_configuration import data_folder_name
from EEG_dataset.array_paths import (
    ordered_array_path, raw_array_path, stft_array_path, validate_ordered_eeg, validate_ordered_stft,
)
from EEG_dataset.welch_features import compute_log_welch, load_eeg_array
import torch.utils.data as Data


def _safe_concat(arr_list, axis, name, primary_dtype=np.float32, fallback_dtype=np.float16):
    """Concatenate with a low-memory fallback dtype when RAM is insufficient."""
    try:
        out = np.concatenate(arr_list, axis=axis)
        return out.astype(primary_dtype, copy=False), primary_dtype
    except MemoryError:
        print("[WARN] {} concatenate OOM in {}. Fallback to {} storage.".format(
            name, primary_dtype, fallback_dtype
        ))
        casted = [a.astype(fallback_dtype, copy=False) for a in arr_list]
        out = np.concatenate(casted, axis=axis)
        return out, fallback_dtype


def _ensure_n1ct(x):
    """Normalize raw shape while preserving valid 4D layouts.

    - 3D [N, C, T]      -> [N, 1, C, T]
    - 4D [N, 1, C, T]   -> keep
    - 4D [N, C, H, W]   -> keep (e.g., image-like/STFT-like tensors)
    - 4D [N, C, T, 1]   -> move singleton to channel axis
    """
    if x.ndim == 3:
        return x[:, np.newaxis, :, :]
    if x.ndim == 4:
        # Common safe case: already [N, 1, C, T]
        if x.shape[1] == 1:
            return x
        # If data was saved as [N, C, T, 1], move singleton axis to channel dim.
        if x.shape[-1] == 1:
            return np.transpose(x, (0, 3, 1, 2))
        # Keep valid 4D non-singleton layout such as [N, C, H, W].
        return x
    raise ValueError("Unsupported raw_data shape {}, expected 3D/4D tensor".format(x.shape))


def _load_stft_with_fallback(base, phase, idx):
    """Preserve file priority and support immutable source-array references."""
    return np.load(stft_array_path(base, phase, idx)).astype(np.float32)


class trainDataset(Dataset):
    def __init__(self, dataset_name="CHB", n=None, ite=1, augmentation=1, using_ictal=1,
                 scaler=0, patient_id=None, patient_name=None, ch_num=1,
                 target_preictal_interval=15, step_preictal=5, use_offline_stft=0, sph_second=None,
                 use_cached_welch=False, interictal_source="legacy"):
        if n is None:
            n = []

        raw_data, frequency_data, label = [], [], []
        self.scaler = scaler
        self.augmentation = augmentation
        self.using_ictal = using_ictal
        self.use_offline_stft = bool(use_offline_stft)
        if self.use_offline_stft and use_cached_welch:
            raise ValueError("Select one frequency representation: STFT or Welch")
        paired = self.use_offline_stft or use_cached_welch
        self.data_path = GetDataPath(dataset_name)
        self.data_type = GetDataType(dataset_name)
        self.patient_id = patient_id
        self.patient_name = patient_name
        self.ch_num = ch_num
        self.target_preictal_interval = target_preictal_interval
        self.step_preictal = step_preictal
        self.sph_second = sph_second
        ordered = interictal_source == "val_interictal"
        if ordered and self.using_ictal:
            raise ValueError("Ordered training uses preictal and val_interictal windows")
        raw_path = ordered_array_path if ordered else raw_array_path
        negative = "val_interictal" if ordered else "interictal"

        if self.use_offline_stft and self.augmentation == 1:
            print("use_offline_stft=1 时关闭在线增强，避免时域增强与离线频域不一致")
            self.augmentation = 0

        for i in n:
            base = os.path.join(self.data_path, self.patient_name, data_folder_name(
                self.target_preictal_interval, self.step_preictal, self.ch_num, self.sph_second
            ))

            preictal_path = raw_path(base, "preictal", i)
            interictal_path = raw_path(base, negative, i)
            preIctal, preictal_frequency = load_eeg_array(preictal_path, cache_welch=use_cached_welch)
            interIctal, interictal_frequency = load_eeg_array(interictal_path, cache_welch=use_cached_welch)
            if ordered:
                validate_ordered_eeg(preIctal, self.ch_num, "preictal", preictal_path)
                validate_ordered_eeg(interIctal, self.ch_num, negative, interictal_path)

            if self.use_offline_stft:
                if ordered:
                    preictal_stft = ordered_array_path(base, "preictal", i, stft=True)
                    interictal_stft = ordered_array_path(base, negative, i, stft=True)
                    preictal_frequency = np.load(preictal_stft, allow_pickle=False)
                    interictal_frequency = np.load(interictal_stft, allow_pickle=False)
                    validate_ordered_stft(preictal_frequency, len(preIctal), self.ch_num, preictal_stft)
                    validate_ordered_stft(interictal_frequency, len(interIctal), self.ch_num, interictal_stft)
                else:
                    preictal_frequency = _load_stft_with_fallback(base, "preictal", i)
                    interictal_frequency = _load_stft_with_fallback(base, "interictal", i)

            if self.using_ictal == 1:
                print("using ictal data")
                Ictal, ictal_frequency = load_eeg_array(raw_array_path(base, "ictal", i), cache_welch=use_cached_welch)
                if self.use_offline_stft:
                    ictal_frequency = _load_stft_with_fallback(base, "ictal", i)
                preIctal = np.concatenate((preIctal, Ictal), 0)
                if paired:
                    preictal_frequency = np.concatenate((preictal_frequency, ictal_frequency), 0)

            if self.augmentation == 1:
                print("doing augmentation")
                temp = []
                indT = np.arange(len(preIctal) * 2)
                for _ in range(ite):
                    tmp = np.concatenate(np.split(preIctal, 2, -1), 0)
                    np.random.shuffle(indT)
                    tmp = tmp[indT]
                    tmp = np.concatenate(np.split(tmp, 2, 0), -1)
                    temp.append(tmp)
                temp.append(preIctal)
                preIctal = np.concatenate(temp, 0)
                if use_cached_welch:
                    augmented_features = [compute_log_welch(augmented) for augmented in temp[:-1]]
                    preictal_frequency = np.concatenate(augmented_features + [preictal_frequency], 0)

            raw_data.append(preIctal)

            if self.scaler == 1:
                ind = np.random.permutation(len(interIctal))
                k = min(int(self.scaler * len(preIctal)), len(interIctal))
                raw_data.append(interIctal[ind[:k], :, :])
                label.append(np.ones((preIctal.shape[0], 1)))
                label.append(np.zeros((k, 1)))
                if paired:
                    frequency_data.extend((preictal_frequency, interictal_frequency[ind[:k]]))
            else:
                raw_data.append(interIctal)
                label.append(np.ones((preIctal.shape[0], 1)))
                label.append(np.zeros((interIctal.shape[0], 1)))
                if paired:
                    frequency_data.extend((preictal_frequency, interictal_frequency))

            print(f"seizure {i}: preictal {preIctal.shape} | {negative} {interIctal.shape}")

        raw_data, raw_storage_dtype = _safe_concat(raw_data, 0, "raw_data")
        label = np.concatenate(label, 0).astype('int64')

        # Keep legacy 4D shape [N,1,C,T] while avoiding accidental 5D expansion.
        raw_data = _ensure_n1ct(raw_data).astype(raw_storage_dtype, copy=False)
        self.x_data = torch.from_numpy(raw_data)
        self.y_data = torch.from_numpy(np.array(label).astype('int64'))

        self.x_stft = None
        self.x_welch = None
        if self.use_offline_stft:
            stft_data, stft_storage_dtype = _safe_concat(frequency_data, 0, "stft_data")
            stft_data = stft_data.astype(stft_storage_dtype, copy=False)
            self.x_stft = torch.from_numpy(stft_data)
        if use_cached_welch:
            self.x_welch = torch.from_numpy(np.concatenate(frequency_data, 0))

        self.len = raw_data.shape[0]
        print("Target {} Dataset : {} {}".format(str(self.augmentation), self.x_data.shape, self.y_data.shape))
        if self.use_offline_stft:
            print("Offline STFT Dataset : {}".format(self.x_stft.shape))
        print("preIctal {} | interIctal {}\n".format(sum(np.array(label) == 1), sum(np.array(label) == 0)))

    def __getitem__(self, index):
        if self.x_welch is not None:
            return (self.x_data[index], self.x_welch[index]), self.y_data[index]
        if self.use_offline_stft and self.x_stft is not None:
            return (self.x_data[index], self.x_stft[index]), self.y_data[index]
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len


# #dataset loader. training set and test set
# train_set = trainDataset("CHB", [1,2,3], ite=1, augmentation = 1, using_ictal=0, scaler = 1,
#                     patient_id="1", patient_name="chb01", ch_num=18, target_preictal_interval=15, step_preictal=1)
# trainloader = Data.DataLoader(dataset = train_set, batch_size = 32, shuffle = True)
# # 打印一个 batch 的数据和标签
# for data, labels in trainloader:
#     print(data.shape, labels.shape)  # [32, 1, 18, 1280]
#     # break  # 打印第一个batch
