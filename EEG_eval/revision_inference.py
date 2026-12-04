"""Reusable checkpoint inference; preserves the original dataset row membership."""

from collections import OrderedDict
import gc
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from EEG_dataset.dataset_test import testDataset
from EEG_dataset.array_paths import stft_array_path
from EEG_dataset.welch_features import WELCH_FEATURE_SPEC
from EEG_eval.prediction_protocol import (
    DUAL_BRANCH_MODELS, canonical_model_name, file_identity, is_dual_branch_model, json_digest,
)
from EEG_utils.eeg_utils import GetDataPath, GetInputChannel, GetModel, GetPatientList, transformer_stft_dimensions


CHANNELS = {int(patient): GetInputChannel("HH", int(patient), 0) for patient in GetPatientList("HH")}
STFT_MODELS = DUAL_BRANCH_MODELS | {"Three_tower_transformer"}


def positive_probabilities(output, batch_count):
    if isinstance(output, (tuple, list)):
        output = output[0]
    values = output.detach().cpu().numpy()
    if batch_count == 1 and values.ndim == 1 and values.size == 2:
        values = values.reshape(1, 2)
    if values.ndim == 0:
        values = values.reshape(1)
    if values.ndim == 1 or (values.ndim == 2 and values.shape[1] == 1):
        score = values.reshape(-1)
        if np.any((score < 0) | (score > 1)):
            score = torch.sigmoid(torch.from_numpy(score)).numpy()
    elif values.ndim == 2 and values.shape[1] == 2:
        if np.all(values >= 0) and np.allclose(values.sum(axis=1), 1, atol=1e-3):
            score = values[:, 1]
        else:
            exponentials = np.exp(values - np.max(values, axis=1, keepdims=True))
            score = exponentials[:, 1] / exponentials.sum(axis=1)
    else:
        raise ValueError("Unsupported prediction output: {}".format(values.shape))
    if len(score) != batch_count or not np.all(np.isfinite(score)):
        raise ValueError("Output probabilities do not match the input batch")
    return np.asarray(score, dtype=float)


def forward_model(model, model_name, data, device):
    if isinstance(data, (tuple, list)):
        raw, frequency = (value.to(device, dtype=torch.float32) for value in data)
    else:
        raw, frequency = data.to(device, dtype=torch.float32), None
    if raw.ndim == 4 and raw.shape[1] == 1 and (is_dual_branch_model(model_name) or model_name == "LMA_EEGNet"):
        raw = raw.squeeze(1)
    if frequency is not None and frequency.ndim == 5 and frequency.shape[1] == 1:
        frequency = frequency.squeeze(1)
    if model_name in STFT_MODELS:
        if frequency is None:
            raise ValueError("{} requires offline STFT".format(model_name))
        output = model(frequency) if model_name == "Three_tower_transformer" else model(raw, frequency)
    elif model_name == "LMA_EEGNet":
        output = model(raw, frequency)
    else:
        output = model(raw)
    return positive_probabilities(output, len(raw))


def _load_checkpoint_state(checkpoint_path):
    """Load a checkpoint on CPU and return a normalized model state dict."""
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError("Checkpoint not found: {}".format(checkpoint_path))

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if isinstance(checkpoint, dict):
        for container_key in ('state_dict', 'model_state_dict'):
            nested_state = checkpoint.get(container_key)
            if isinstance(nested_state, dict):
                checkpoint = nested_state
                break
    if not isinstance(checkpoint, dict):
        raise TypeError(
            "Checkpoint must contain a state dict, got {}: {}".format(
                type(checkpoint).__name__, checkpoint_path
            )
        )

    state_dict = checkpoint
    if state_dict and all(str(key).startswith('module.') for key in state_dict):
        state_dict = {
            str(key)[len('module.'):]: value for key, value in state_dict.items()
        }
    return state_dict


def _infer_dual_branch_base_channels(state_dict, checkpoint_path):
    """Infer the Dual_Branch_Net U-Net width stored in a legacy state-dict checkpoint."""
    candidate_keys = (
        'time_branch.enc1.0.weight',
        'freq_branch.enc1.0.weight',
    )
    inferred_values = []
    for key in candidate_keys:
        weight = state_dict.get(key)
        if weight is not None and getattr(weight, 'ndim', 0) >= 1:
            inferred_values.append(int(weight.shape[0]))

    if not inferred_values:
        raise KeyError(
            "Cannot infer Dual_Branch_Net base_channels from checkpoint: {}".format(
                checkpoint_path
            )
        )
    if len(set(inferred_values)) != 1:
        raise ValueError(
            "Inconsistent Dual_Branch_Net branch widths {} in checkpoint: {}".format(
                inferred_values, checkpoint_path
            )
        )
    return inferred_values[0]


class DatasetCache:
    def __init__(self, args, capacity=2):
        self.args = args
        self.capacity = capacity
        self.entries = OrderedDict()

    def get(self, patient_id, fold_id, model_name, *, input_files=None):
        model_name = canonical_model_name(model_name)
        stft = model_name in STFT_MODELS
        welch = model_name == "LMA_EEGNet"
        key = (patient_id, fold_id, stft, welch, json_digest(input_files) if input_files is not None else None)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        while len(self.entries) >= self.capacity:
            self.entries.popitem(last=False)
            gc.collect()
        dataset = testDataset(
            self.args.dataset_name, fold_id, using_ictal=0,
            patient_id=patient_id,
            patient_name=GetPatientList(self.args.dataset_name)[str(patient_id)],
            ch_num=CHANNELS[patient_id] if self.args.dataset_name == "HH" else self.args.ch_num,
            target_preictal_interval=self.args.target_preictal_interval,
            step_preictal=self.args.step_preictal,
            use_offline_stft=int(stft),
            sph_second=self.args.sph_second,
            use_cached_welch=welch,
            **({"input_files": input_files} if input_files is not None else {}),
        )
        self.entries[key] = dataset
        return dataset

    def clear(self):
        self.entries.clear()
        gc.collect()


class CheckpointInference:
    def __init__(self, args, checkpoint_path, model_name, patient_id, dataset_cache):
        self.args = args
        self.path = Path(checkpoint_path)
        self.model_name = canonical_model_name(model_name)
        self.patient_id = patient_id
        self.datasets = dataset_cache
        self.device = torch.device("cuda:{}".format(args.device_number) if args.using_cuda else "cpu")
        self.model = None

    def _signature(self, fold_id, timeline):
        files = dict(timeline["array_files"])
        if timeline.get("interictal_source") == "val_interictal":
            for name, identity in files.items():
                if file_identity(identity["path"]) != identity:
                    raise ValueError(f"Evaluation {name} array changed: {identity['path']}")
        elif self.model_name in STFT_MODELS:
            base = Path(files["preictal"]["path"]).parent
            for phase in ("preictal", "interictal", "ictal"):
                found = stft_array_path(base, phase, fold_id)
                files[phase + "_stft"] = file_identity(found)
        return {
            "inference_version": 1,
            "checkpoint": file_identity(self.path),
            "inference_code": file_identity(__file__),
            "model": self.model_name, "patient_id": self.patient_id, "fold_id": fold_id,
            "position_embedding": self.args.position_embedding,
            "source_files": files,
            **({"welch_features": WELCH_FEATURE_SPEC} if self.model_name == "LMA_EEGNet" else {}),
        }

    def _build_model(self, dataset):
        state = _load_checkpoint_state(self.path)
        kwargs = transformer_stft_dimensions(dataset) if self.model_name == "Three_tower_transformer" else {}
        if is_dual_branch_model(self.model_name):
            version = state.get("_architecture_version")
            version = None if version is None else int(version)
            if version != 8:
                raise ValueError(f"{self.model_name} requires a version-8 checkpoint; found {version}")
            kwargs["dual_branch_base_channels"] = _infer_dual_branch_base_channels(state, self.path)
        channels = GetInputChannel(
            self.args.dataset_name, self.patient_id,
            CHANNELS[self.patient_id] if self.args.dataset_name == "HH" else self.args.ch_num,
        )
        model = GetModel(
            channels, self.args.device_number, self.model_name,
            self.args.dataset_name, self.args.position_embedding, **kwargs
        )
        model.load_state_dict(state, strict=True)
        self.model = model.to(self.device).eval()

    def scores(self, fold_id, timeline):
        signature = self._signature(fold_id, timeline)
        cache_root = Path(self.args.score_cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path = cache_root / (json_digest(signature) + ".npz")
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                if json.loads(str(cached["signature"].item())) != signature:
                    raise ValueError("Inference cache signature mismatch")
                return cached["probability"].copy(), float(cached["seconds_per_window"].item())
        inputs = ({"input_files": signature["source_files"]}
                  if timeline.get("interictal_source") == "val_interictal" else {})
        dataset = self.datasets.get(self.patient_id, fold_id, self.model_name, **inputs)
        if inputs and (dataset.interictal_length != timeline["interictal_count"]
                       or dataset.preictal_length != timeline["preictal_count"]):
            raise ValueError("Inference input phase lengths differ from the evaluation timeline")
        if self.model is None:
            self._build_model(dataset)
        batch_size = self.args.batch_size
        while True:
            try:
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                start = time.perf_counter()
                chunks = []
                with torch.inference_mode():
                    for data, _ in loader:
                        chunks.append(forward_model(self.model, self.model_name, data, self.device))
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                seconds_per_window = (time.perf_counter() - start) / len(dataset)
                probability = np.concatenate(chunks)
                break
            except torch.cuda.OutOfMemoryError:
                if batch_size <= 1:
                    raise
                chunks = []
                batch_size = max(1, batch_size // 2)
                torch.cuda.empty_cache()
                print("  CUDA memory retry: batch_size={}".format(batch_size), flush=True)
        if len(probability) != timeline["interictal_count"] + timeline["preictal_count"]:
            raise ValueError("Inference changed original dataset membership")
        if inputs and self._signature(fold_id, timeline) != signature:
            raise ValueError("Evaluation inputs changed during inference")
        np.savez_compressed(
            cache_path, probability=probability,
            seconds_per_window=seconds_per_window,
            signature=json.dumps(signature, sort_keys=True),
        )
        return probability, seconds_per_window

    def close(self):
        self.model = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
