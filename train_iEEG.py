# -*- coding: utf-8 -*-
"""
Created on Mon Apr 26 14:37:03 2021

@author: phantom

# one example of training on CHB : 
python train.py --dataset_name=CHB --model_name=TA_STS_ConvNet --device_number=1 --patient_id=1 --step_preictal=1 --ch_num=18
"""

from __future__ import print_function
import torch.utils.data
import argparse
import numpy as np
import torch.utils.data as Data
from EEG_dataset.dataset_train import trainDataset
from EEG_dataset.dataset_test import testDataset
from EEG_trainer.trainer import Trainer
from EEG_trainer.dual_branch_trainer import (
    DualBranchTrainer, add_dual_branch_training_arguments,
    checkpoint_training_protocol as training_checkpoint_protocol,
    dual_branch_training_suffix,
)
from EEG_utils.eeg_utils import GetPatientList, GetSeizureList, GetInputChannel, GetModel, transformer_stft_dimensions, GetLoss
import torch
from torch.nn.parameter import UninitializedParameter
import random
import os
import time
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from EEG_eval.data_configuration import configure_hh_paths, experiment_name, folds_for_args, hh_patient_args
from EEG_eval.revision_cli import parse_bool
from EEG_eval.prediction_protocol import (
    DEFAULT_MODELS, SUPPORTED_MODELS, DUAL_BRANCH_MODELS, PredictionProtocol,
    canonical_model_name, model_display_name, is_dual_branch_model, causal_mean, evaluate_prediction, json_digest,
    load_timeline, select_validation_threshold, unique_model_names,
)


def _score_from_output(output):
    """Convert model output to positive-class probabilities."""
    out_np = output.detach().cpu().numpy()
    if out_np.ndim == 1:
        score = out_np
        if score.min() < 0 or score.max() > 1:
            score = 1.0 / (1.0 + np.exp(-score))
    elif out_np.ndim == 2 and out_np.shape[1] == 1:
        score = out_np[:, 0]
        if score.min() < 0 or score.max() > 1:
            score = 1.0 / (1.0 + np.exp(-score))
    elif out_np.ndim == 2 and out_np.shape[1] == 2:
        row_sum = out_np.sum(axis=1)
        if np.all(out_np >= 0) and np.allclose(row_sum, 1.0, atol=1e-3):
            probabilities = out_np
        else:
            shifted = out_np - np.max(out_np, axis=1, keepdims=True)
            exp_output = np.exp(shifted)
            probabilities = exp_output / np.sum(exp_output, axis=1, keepdims=True)
        score = probabilities[:, 1]
    else:
        raise ValueError("Unsupported model output shape: {}".format(out_np.shape))
    return score.reshape(-1)


def _smooth_probability(values, window_size):
    """Causal smoothing of one continuous segment."""
    return causal_mean(values, window_size)


from EEG_eval.validation_calibration import (
    _prediction_protocol, _validation_timeline, _validation_alarm_metrics,
    _select_validation_threshold, _calibrate_validation_threshold, require_matching_training_calibration,
)


def setup_seed(seed):
    '''
    set up seed for cuda and numpy
    '''
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.enabled = True 
    torch.backends.cudnn.benchmark = True


def _save_nested_checkpoint(checkpoint_path, state_dict, threshold, history=None):
    if checkpoint_path.exists():
        raise FileExistsError("Nested checkpoint already exists: {}".format(checkpoint_path))
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    threshold_path = checkpoint_path.with_name(checkpoint_path.stem + "_threshold.json")
    metadata = {threshold_path: threshold}
    if history is not None:
        metadata[checkpoint_path.with_suffix(".history.json")] = history
    with TemporaryDirectory(dir=checkpoint_path.parent) as directory:
        staging = Path(directory)
        for path, values in metadata.items():
            with (staging / path.name).open("w", encoding="utf-8") as stream:
                json.dump(values, stream, indent=2)
        torch.save(state_dict, staging / checkpoint_path.name)
        # Keep concurrent writers from publishing a mixture of fold artifacts.
        with (checkpoint_path.parent / ".checkpoint.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            if checkpoint_path.exists():
                raise FileExistsError("Nested checkpoint already exists: {}".format(checkpoint_path))
            # Resume treats the weight file as the completion marker for the fold.
            for path in metadata:
                (staging / path.name).replace(path)
            (staging / checkpoint_path.name).replace(checkpoint_path)
        
def main(train, val, test_id, patient_name, args):
    '''
    training process
    train : seizures for training. example : [1,2,3,4]
    val : seizure for validation. example : 0
    test_id : outer held-out seizure id used for fold naming (final test split)
    patient_name: patient name
    args : args
    '''
    args = hh_patient_args(args, args.patient_id)
    patient_id=args.patient_id
    cuda=args.cuda
    device_number=args.device_number
    seed=args.seed
    ch_num=args.ch_num
    batch_size=args.batch_size
    model_name = canonical_model_name(args.model_name)
    loss = training_loss_name(model_name, args.loss)
    args.loss = loss
    dataset_name=args.dataset_name
    checkpoint_dir=args.checkpoint_dir
    target_preictal_interval=args.target_preictal_interval
    transfer_learning=args.transfer_learning
    lock_model=args.lock_model
    domain_adaptation=args.domain_adaptation
    augmentation=args.augmentation
    step_preictal=args.step_preictal
    dual_branch = model_name in DUAL_BRANCH_MODELS
    from train import validate_nested_split
    validate_nested_split(train, val, test_id, folds_for_args(args, GetSeizureList(dataset_name))[str(patient_id)])
    using_ictal=args.using_ictal
    position_embedding = args.position_embedding
    use_offline_stft = int(args.use_offline_stft)

    # STFT-input models must read precomputed STFT tensors.
    from EEG_eval.revision_inference import STFT_MODELS
    stft_required_models = STFT_MODELS
    use_cached_welch = model_name == "LMA_EEGNet"
    if model_name in stft_required_models and use_offline_stft != 1:
        print("[INFO] model {} requires STFT input, auto set use_offline_stft=1".format(model_name))
        use_offline_stft = 1

    #cuda and random seed
    args.cuda = cuda = cuda and torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(device_number)
    print("set cuda device : ", device_number)
    setup_seed(seed) 
    
    #dataset loader. training set and validation set
    input_channel=GetInputChannel(dataset_name, patient_id, ch_num)
    dataset_options = dict(patient_id=patient_id, patient_name=patient_name, ch_num=input_channel,
                           target_preictal_interval=target_preictal_interval, step_preictal=step_preictal,
                           sph_second=args.sph_second, interictal_source="val_interictal")
    if dual_branch:
        from EEG_dataset.paired_mmap import PairedMmapDataset
        train_set = PairedMmapDataset(dataset_name, train, training=True, **dataset_options)
        val_set = PairedMmapDataset(dataset_name, [val], training=False, **dataset_options)
    else:
        dataset_options.update(using_ictal=using_ictal, use_offline_stft=use_offline_stft,
                               use_cached_welch=use_cached_welch)
        train_set = trainDataset(dataset_name, train, ite=1, augmentation=augmentation, scaler=0, **dataset_options)
        val_set = testDataset(dataset_name, val, **dataset_options)
    trainloader = Data.DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(seed))
    # Alarm calibration depends on validation samples remaining in temporal order.
    valloader = Data.DataLoader(dataset=val_set, batch_size=batch_size, shuffle=False)
    # Fail before training if source timestamps have not been verified.
    _validation_timeline(val_set, args)
    
    model = GetModel(
        input_channel,
        device_number,
        model_name,
        dataset_name,
        position_embedding,
        dual_branch_base_channels=args.dual_branch_base_channels,
        **(transformer_stft_dimensions(train_set) if model_name == "Three_tower_transformer" else {}),
    )

        
    #whether using transfer learning. load pre-trained model weights
    if transfer_learning:
        print("loading pre-trained model")
        if domain_adaptation:
            print("load Domain adaptation transfer weights")
            model.load_state_dict(torch.load('{}/{}/{}/{}/patient{}_{}_source.pth'.format(checkpoint_dir, dataset_name, model_name, patient_id, patient_id, val)))
        else:
            print("load transfer weights")
            model.load_state_dict(torch.load('{}/{}/{}/{}/patient{}_source.pth'.format(checkpoint_dir, dataset_name, model_name, patient_id, patient_id)))
            
    # Parameter count (safe for Lazy modules before first forward).
    param_count = 0
    uninitialized_params = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if isinstance(param, UninitializedParameter):
            uninitialized_params += 1
            continue
        param_count += param.numel()

    param_size_mb = param_count * 4 / (1024 ** 2)  # float32: 每个参数 4 字节，转换为 MB
    print('参数量: {:,}  参数大小: {:.2f} MB'.format(param_count, param_size_mb))
    if uninitialized_params > 0:
        print('[INFO] {} trainable parameter tensor(s) are lazy-uninitialized and will be initialized on first forward.'.format(uninitialized_params))

    #cuda
    if cuda:
        model = model.cuda()
        
    #loss and optimizer
    print("Loss : {}".format(loss))
    Loss = GetLoss(loss)
    trainer_class = DualBranchTrainer if dual_branch else Trainer
    trainer = trainer_class(model, Loss, trainloader, valloader, args)
    
    #training
    print("Training...")
    model, train_acc_list,train_loss_list = trainer.train()

    if dual_branch:
        protocol = _prediction_protocol(args)
        sop_second, refractory_second = protocol.sop_sec, protocol.refractory_sec
        calibration_fields = {"threshold_source": "pooled_inner_validation_at_test"}
    else:
        threshold, threshold_metrics, sop_second, refractory_second = _calibrate_validation_threshold(
            model, trainer, valloader, val_set, args
        )
        calibration_fields = {
            **{key: value for key, value in threshold_metrics.items() if key not in ("sensitivity", "fpr_per_hour")},
            "threshold_source": "training_validation_seizure_provisional",
            "validation_sensitivity": threshold_metrics["sensitivity"],
        }
        print("validation threshold = {:.3f} | persistence = {}s | sensitivity {:.2%} | FPR/h {:.4f}".format(
            threshold, threshold_metrics["persistence_second"], threshold_metrics["sensitivity"],
            threshold_metrics["fpr_per_hour"]
        ))

    # Include outer test id and inner val id in filename for nested split tracking.
    checkpoint_path = Path(checkpoint_dir) / "model" / dataset_name / model_name / str(patient_id) / (
        "patient{}_test{}_val{}.pth".format(patient_id, test_id, val))
    history = None
    if dual_branch:
        history = {"best_epoch": trainer.best_epoch, "best_validation": trainer.best_metrics,
                   "epochs": trainer.history}
    threshold_data = {
        **calibration_fields,
        "dataset": dataset_name,
        "model": model_name,
        "model_variant": "v8" if dual_branch else "original",
        "attention_ablation": "full" if dual_branch else None,
        "best_epoch": getattr(trainer, "best_epoch", None),
        "best_validation": getattr(trainer, "best_metrics", None),
        "training_configuration": {key: getattr(args, key) for key in (
            "seed", "batch_size", "num_epochs", "learning_rate", "weight_decay",
            "early_stop_patience", "dual_branch_base_channels")},
        "position_embedding": position_embedding,
        "loss": loss,
        "fold_manifest": str(getattr(args, "fold_manifest", None)),
        "preictal_definition": {"sph_sec": args.sph_second, "sop_sec": sop_second},
        "protocol": training_checkpoint_protocol(args, model_name),
        "validation_timeline_sha256": json_digest(_validation_timeline(val_set, args)),
        "patient_id": patient_id,
        "test_id": test_id,
        "val_id": val,
        "train_ids": list(train),
        "moving_average_length": args.moving_average_length,
        "sph_second": args.sph_second,
        "sop_second": sop_second,
        "refractory_second": refractory_second,
        "max_fpr_per_hour": args.max_fpr_per_hour,
    }
    if dual_branch:
        threshold_data["training_configuration"]["hard_negative_weight"] = getattr(args, "hard_negative_weight", 1.0)
        threshold_data["training_configuration"].update(trainer.regularization)
        threshold_data["training_configuration"]["channel_mask"] = trainer.channel_mask
    _save_nested_checkpoint(checkpoint_path, model.state_dict(), threshold_data, history)

    #validation
    print("Validation...")
    test_acc, test_loss, index_list, target_list = trainer.test()
    
    return train_acc_list, train_loss_list, test_acc, test_loss, index_list, target_list, param_size_mb

ROOT = Path(__file__).resolve().parent


def training_loss_name(model_name, requested):
    binary_probability = is_dual_branch_model(model_name)
    if requested in (None, "auto"):
        return "BCE" if binary_probability else "CE"
    if (binary_probability and requested != "BCE") or (not binary_probability and requested == "BCE"):
        raise ValueError("{} requires {} loss".format(model_name, "BCE" if binary_probability else "CE or FL"))
    return requested


def nested_training_plan(args):
    folds = folds_for_args(args, GetSeizureList("HH"))
    if args.patient_id is not None and args.patient_ids is not None:
        raise ValueError("Use either --patient_id or --patient_ids")
    if args.models and args.model_name:
        raise ValueError("Use either --models or --model_name")
    patients = [args.patient_id] if args.patient_id is not None else (args.patient_ids or [int(pid) for pid in folds])
    models = args.models or [args.model_name or "Dual_Branch_Net"]
    supported = {canonical_model_name(model) for model in SUPPORTED_MODELS}
    plan = []
    for requested in unique_model_names(models):
        model = canonical_model_name(requested)
        if model not in supported:
            raise ValueError("Select a supported HH training model")
        loss = training_loss_name(model, args.loss)
        for patient in dict.fromkeys(patients):
            patient_args = hh_patient_args(args, patient)
            if str(patient) not in folds:
                raise ValueError("HH patient {} has no eligible nested folds; inspect the fold manifest".format(patient))
            ids = folds[str(patient)]
            if len(ids) < 3:
                raise ValueError("HH nested training needs three distinct seizure folds")
            for test in ids:
                for validation in ids:
                    if test == validation:
                        continue
                    training = [fold for fold in ids if fold not in (test, validation)]
                    checkpoint_root = (Path(patient_args.checkpoint_dir) if patient_args.checkpoint_dir is not None else
                        ROOT / "experiments" / experiment_name(args.sph_second, args.sop_second or 900, "HH"))
                    weight = checkpoint_root / "model" / "HH" / model / str(patient) / (
                        "patient{}_test{}_val{}.pth".format(patient, test, validation))
                    plan.append({"dataset": "HH", "model": requested, "checkpoint_model": model,
                                 "loss": loss, "patient_id": patient, "outer_test_id": test,
                                 "inner_val_id": validation, "train_ids": training,
                                 "fold_manifest": patient_args.fold_manifest,
                                 "timeline_root": patient_args.timeline_root,
                                 "checkpoint_path": str(weight), "checkpoint_exists": weight.is_file()})
    return plan


def build_parser():
    parser = argparse.ArgumentParser(description='Seizure predicting on HH/CHB Dataset')
    parser.add_argument('--device_number', type=int, default=0, metavar='CUDA device number')
    parser.add_argument('--ch_num', type=int, default=0, metavar='number of channel')
    parser.add_argument('--model_name', type=model_display_name, choices=SUPPORTED_MODELS, default=None)
    parser.add_argument('--models', nargs='+', type=model_display_name, choices=SUPPORTED_MODELS)
    parser.add_argument('--dataset_name', type=str, default="HH", choices=("HH",))
    parser.add_argument('--target_preictal_interval', type=int, default=15, metavar='how long we decide as preictal. Default set to 15 min')
    parser.add_argument('--step_preictal', type=int, default=5, metavar='step of sliding window (second)')
    parser.add_argument('--loss', choices=("auto", "BCE", "CE", "FL"), default="auto")
    parser.add_argument('--seed', type=int, default=20250830, metavar='random seed')
    parser.add_argument('--transfer_learning', type=parse_bool, default=False, metavar="whether using transfer learning")
    parser.add_argument('--lock_model', type=parse_bool, default=False, metavar="whether locking the shallow layers")
    parser.add_argument('--domain_adaptation', type=parse_bool, default=False, metavar="whether train using domain adaption")
    parser.add_argument('--position_embedding', type=parse_bool, default=False, metavar="whether train use position embedding")
    parser.add_argument('--checkpoint_dir', type=str, default=None, metavar='model save path')
    parser.add_argument('--log-interval', type=int, default=4, metavar='N')
    parser.add_argument('--to_train', type=parse_bool, default=True)
    parser.add_argument('--TestWhenTraining', type=int, default=1, metavar="whether to test when training on each epoch")
    parser.add_argument('--cuda', type=parse_bool, default=True, metavar="whether to use cuda")
    parser.add_argument("--augmentation", type=int, default=0, metavar='whether to use data augmentation')
    parser.add_argument("--using_ictal", type=int, default=0, metavar='whether to use ictal data')
    parser.add_argument('--balance', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--batch_size', type=int, default=8, metavar='batchsize')
    parser.add_argument('--learning_rate', type=float, default=0.001, metavar='learning rate')  #0.001
    parser.add_argument('--test_every', type=int, default=5, metavar='N')
    parser.add_argument('--learning_rate_decay', type=float, default=1.0, metavar='N')
    parser.add_argument('--weight_decay', type=float, default=5e-4, metavar='N')
    add_dual_branch_training_arguments(parser)
    parser.add_argument('--num_epochs', type=int, default=100, metavar='number of epochs')
    parser.add_argument('--early_stop_patience', type=int, default=15, metavar='N')
    parser.add_argument('--moving_average_length', type=int, default=15)
    parser.add_argument('--persistence_second', type=float, default=5.0,
                        help='legacy diagnostic option; training calibrates persistence on inner validation')
    parser.add_argument('--sph_second', type=float, default=300.0)
    parser.add_argument('--sop_second', type=float, default=None)
    parser.add_argument('--refractory_second', type=float, default=None)
    parser.add_argument('--th_min', type=float, default=0.05)
    parser.add_argument('--th_max', type=float, default=0.95)
    parser.add_argument('--th_step', type=float, default=0.05)
    parser.add_argument('--max_fpr_per_hour', type=float, default=0.2)
    parser.add_argument('--use_offline_stft', type=int, default=0, metavar='0/1: read precomputed STFT features')
    parser.add_argument('--dual_branch_base_channels', type=int, default=None)
    parser.add_argument('--hard_negative_weight', type=float, default=0.0,
                        help='Extra BCE weight for hard interictal windows (0 disables it)')
    parser.add_argument('--resume_skip_trained', type=int, choices=(0, 1), default=1, metavar='1: skip fold if model file already exists')
    parser.add_argument('--resume_patient_id', type=int, default=-1, metavar='resume gate patient id, -1 means all')
    parser.add_argument('--resume_test_id', type=int, default=-1, metavar='resume gate test seizure id, -1 disable gate')
    parser.add_argument('--resume_val_id', type=int, default=-1, metavar='resume gate val seizure id, -1 disable gate')
    parser.add_argument('--patient_ids', type=int, nargs='+', default=None)
    parser.add_argument('--patient_id', type=int, default=None)
    parser.add_argument('--timeline_root', default=None)
    parser.add_argument('--fold_manifest', default=None)
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--plan_output', type=Path)
    return parser


def cli_main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        training_suffix = dual_branch_training_suffix(args)
    except ValueError as error:
        parser.error(str(error))
    if args.checkpoint_dir is None:
        experiment = experiment_name(args.sph_second, args.sop_second or args.target_preictal_interval * 60, "HH")
        requested_models = args.models or [args.model_name or "Dual_Branch_Net"]
        if any(is_dual_branch_model(model) for model in requested_models):
            experiment += "_dual_v8"
        args.checkpoint_dir = str(ROOT / "experiments" / (experiment + "_val_interictal" + training_suffix))
    configure_hh_paths(args, ROOT)

    if args.using_ictal != 0:
        raise ValueError("The prediction protocol uses only interictal and preictal data; use --using_ictal 0")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    plan = nested_training_plan(args)
    if training_suffix and any(case["checkpoint_model"] not in DUAL_BRANCH_MODELS for case in plan):
        parser.error('--regularization, --channel_mask and --auxiliary_heads 0 are only supported for Dual_Branch_Net training')
    protocols = {model: training_checkpoint_protocol(args, model)
                 for model in dict.fromkeys(case["checkpoint_model"] for case in plan)}
    if args.plan_output:
        protocol_metadata = next(iter(protocols.values())) if protocols else training_checkpoint_protocol(args)
        if any(protocol != protocol_metadata for protocol in protocols.values()):
            protocol_metadata = {"by_model": protocols}
        args.plan_output.parent.mkdir(parents=True, exist_ok=True)
        with args.plan_output.open("x", encoding="utf-8") as stream:
            json.dump({"dataset": "HH", "protocol": protocol_metadata,
                       "data_split_manifest": json.loads(Path(args.fold_manifest).read_text(encoding="utf-8")),
                       "patient_data_contexts": {
                           str(patient): {
                               "fold_manifest": selected.fold_manifest,
                               "timeline_root": selected.timeline_root,
                               "data_split_manifest": json.loads(Path(selected.fold_manifest).read_text(encoding="utf-8")),
                           }
                           for patient in dict.fromkeys(case["patient_id"] for case in plan)
                           for selected in [hh_patient_args(args, patient)]
                       },
                       "expected_checkpoints": len(plan), "splits": plan}, stream, ensure_ascii=False, indent=2)
    print("Nested HH plan: {} checkpoints ({} existing)".format(
        len(plan), sum(case["checkpoint_exists"] for case in plan)), flush=True)
    if args.dry_run:
        return 0
    from train import require_nested_data_files
    require_nested_data_files(args, plan)
    patient_names = GetPatientList("HH")
    gate_enabled = args.resume_test_id >= 0 and args.resume_val_id >= 0
    gate_open = not gate_enabled
    for case in plan:
        if not gate_open:
            gate_open = ((args.resume_patient_id < 0 or case["patient_id"] == args.resume_patient_id)
                         and case["outer_test_id"] == args.resume_test_id and case["inner_val_id"] == args.resume_val_id)
            if not gate_open:
                continue
        if case["checkpoint_exists"]:
            if args.resume_skip_trained:
                require_matching_training_calibration(case["checkpoint_path"], protocols[case["checkpoint_model"]])
                print("[RESUME] existing checkpoint: " + case["checkpoint_path"], flush=True)
                continue
            raise FileExistsError("Existing HH checkpoint preserved: " + case["checkpoint_path"])
        task_args = hh_patient_args(args, case["patient_id"])
        task_args.ch_num = GetInputChannel("HH", case["patient_id"], 0)
        task_args.model_name = case["checkpoint_model"]
        task_args.loss = case["loss"]
        from EEG_eval.revision_inference import STFT_MODELS
        task_args.use_offline_stft = int(task_args.model_name in STFT_MODELS)
        started = time.time()
        main(case["train_ids"], case["inner_val_id"], case["outer_test_id"],
             patient_names[str(case["patient_id"])], task_args)
        print("{} patient {} test {} val {}: {:.1f} s".format(case["model"], case["patient_id"],
            case["outer_test_id"], case["inner_val_id"], time.time() - started), flush=True)
        if task_args.cuda:
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())
