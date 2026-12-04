# -*- coding: utf-8 -*-
"""CHB-MIT nested leave-one-seizure-out training.

Each checkpoint holds out an outer test fold and a different inner validation
fold. Only the inner fold is passed to Trainer and used to calibrate alarms.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.utils.data as Data
from torch.nn.parameter import UninitializedParameter

from EEG_dataset.array_paths import ordered_array_path
from EEG_dataset.dataset_train import trainDataset
from EEG_dataset.dataset_test import testDataset
from EEG_dataset.paired_mmap import PairedMmapDataset
from EEG_trainer.trainer import Trainer
from EEG_trainer.dual_branch_trainer import (
    DualBranchTrainer, add_dual_branch_training_arguments,
    checkpoint_training_protocol as training_checkpoint_protocol,
    dual_branch_channel_mask_configuration, dual_branch_regularization_configuration, dual_branch_training_suffix,
)
from EEG_utils.eeg_utils import GetDataPath, GetPatientList, GetSeizureList, GetInputChannel, GetModel, transformer_stft_dimensions, GetLoss, mkdir
from EEG_eval.prediction_protocol import (
    DUAL_BRANCH_MODELS, SUPPORTED_MODELS,
    canonical_model_name, model_display_name, is_dual_branch_model, json_digest, unique_model_names,
)
from EEG_eval.revision_cli import parse_bool
from EEG_eval.data_configuration import configure_chb_paths, data_folder_name, folds_for_args, experiment_name
from EEG_eval.revision_inference import STFT_MODELS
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

def main(train, val, test_id, patient_name, args):
    '''
    training process
    train : seizures for training. example : [1,2,3,4]
    val : seizure for validation. example : 0
    test_id : outer held-out seizure id used for fold naming (final test split)
    patient_name: patient name
    args : args
    '''
    validate_nested_split(train, val, test_id, folds_for_args(args, GetSeizureList(args.dataset_name))[str(args.patient_id)])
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
    using_ictal=args.using_ictal
    position_embedding = args.position_embedding
    use_offline_stft = int(args.use_offline_stft)

    # STFT-input models must read precomputed STFT tensors.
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

    #mkdir and save weights
    mkdir("{}/model/{}/{}/{}".format(checkpoint_dir, dataset_name, model_name, patient_id))
    # Include outer test id and inner val id in filename for nested split tracking.
    checkpoint_path = "{}/model/{}/{}/{}/patient{}_test{}_val{}.pth".format(
        checkpoint_dir, dataset_name, model_name, patient_id, patient_id, test_id, val
    )
    if Path(checkpoint_path).exists():
        raise FileExistsError("Nested checkpoint already exists: {}".format(checkpoint_path))
    torch.save(model.state_dict(), checkpoint_path)
    if dual_branch:
        with Path(checkpoint_path).with_suffix(".history.json").open("x", encoding="utf-8") as stream:
            json.dump({"best_epoch": trainer.best_epoch, "best_validation": trainer.best_metrics,
                       "epochs": trainer.history}, stream, indent=2)
    threshold_path = "{}/model/{}/{}/{}/patient{}_test{}_val{}_threshold.json".format(
        checkpoint_dir, dataset_name, model_name, patient_id, patient_id, test_id, val
    )
    training_configuration = {key: getattr(args, key) for key in (
        "seed", "batch_size", "num_epochs", "learning_rate", "weight_decay",
        "early_stop_patience", "dual_branch_base_channels")}
    if dual_branch:
        training_configuration.update(trainer.regularization)
        training_configuration["channel_mask"] = trainer.channel_mask
    with open(threshold_path, "w", encoding="utf-8") as threshold_file:
        json.dump({
            **calibration_fields,
            "dataset": dataset_name,
            "model": model_name,
            "model_variant": "v8" if dual_branch else "original",
            "attention_ablation": "full" if dual_branch else None,
            "best_epoch": getattr(trainer, "best_epoch", None),
            "best_validation": getattr(trainer, "best_metrics", None),
            "training_configuration": training_configuration,
            "position_embedding": position_embedding,
            "loss": loss,
            "training_objective": loss,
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
        }, threshold_file, indent=2)

    #validation
    print("Validation...")
    test_acc, test_loss, index_list, target_list = trainer.test()
    
    return train_acc_list, train_loss_list, test_acc, test_loss, index_list, target_list, param_size_mb


ROOT = Path(__file__).resolve().parent


def validate_nested_split(train_ids, val_id, test_id, all_ids):
    train_ids = list(train_ids)
    if val_id == test_id or val_id in train_ids or test_id in train_ids:
        raise ValueError("Train, inner validation and outer test must be disjoint")
    if not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("Training IDs must be nonempty and unique")
    if set(train_ids + [val_id, test_id]) != set(all_ids):
        raise ValueError("Nested split must cover exactly the configured patient folds")


def require_nested_data_files(args, plan):
    root = Path(GetDataPath(args.dataset_name))
    names = GetPatientList(args.dataset_name)
    stft_modes = (False, True) if any(case["checkpoint_model"] in STFT_MODELS for case in plan) else (False,)
    missing = []
    checked = set()
    for case in plan:
        patient = case["patient_id"]
        if patient in checked:
            continue
        checked.add(patient)
        requested_channels = args.ch_num if args.dataset_name == "CHB" else 0
        channels = GetInputChannel(args.dataset_name, patient, requested_channels)
        base = root / names[str(patient)] / data_folder_name(
            args.target_preictal_interval, args.step_preictal, channels, args.sph_second)
        folds = sorted([*case["train_ids"], case["inner_val_id"], case["outer_test_id"]])
        for fold in folds:
            for phase in ("preictal", "val_interictal"):
                for stft in stft_modes:
                    path = ordered_array_path(base, phase, fold, stft=stft)
                    if not path.is_file():
                        missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing prepared nested-fold files:\n" + "\n".join(missing))


def training_loss_name(model_name, requested):
    """Match the loss to each supported model output contract."""
    binary_probability = is_dual_branch_model(model_name)
    if requested in (None, "auto"):
        return "BCE" if binary_probability else "CE"
    if (binary_probability and requested != "BCE") or (not binary_probability and requested == "BCE"):
        raise ValueError("{} requires {} loss for its output shape".format(
            model_name, "BCE" if binary_probability else "CE or FL"))
    return requested


def nested_training_plan(args):
    names = GetPatientList(args.dataset_name)
    folds = folds_for_args(args, GetSeizureList(args.dataset_name))
    if args.patient_id is not None and args.patient_ids is not None:
        raise ValueError("Use either --patient_id or --patient_ids")
    patient_ids = ([args.patient_id] if args.patient_id is not None
                   else (args.patient_ids or [int(key) for key in folds]))
    if args.models and args.model_name:
        raise ValueError("Use either --models or --model_name")
    models = args.models or [args.model_name or "Dual_Branch_Net"]
    if any(canonical_model_name(model) not in {canonical_model_name(m) for m in SUPPORTED_MODELS} for model in models):
        raise ValueError("Select a supported training model")
    plan = []
    for requested_model in unique_model_names(models):
        model = canonical_model_name(requested_model)
        loss_name = training_loss_name(model, args.loss)
        for patient_id in dict.fromkeys(patient_ids):
            if str(patient_id) not in folds:
                raise ValueError("CHB patient {} has no eligible nested folds; inspect the fold manifest".format(patient_id))
            ids = list(folds[str(patient_id)])
            for test_id in ids:
                for val_id in ids:
                    if test_id == val_id:
                        continue
                    train_ids = [sid for sid in ids if sid not in (val_id, test_id)]
                    validate_nested_split(train_ids, val_id, test_id, ids)
                    checkpoint_root = Path(args.checkpoint_dir) if args.checkpoint_dir is not None else (
                        ROOT / "experiments" / experiment_name(args.sph_second, args.sop_second or args.target_preictal_interval * 60))
                    weight = checkpoint_root / "model" / args.dataset_name / model / str(patient_id) / (
                        "patient{}_test{}_val{}.pth".format(patient_id, test_id, val_id))
                    plan.append({
                        "dataset": args.dataset_name, "model": requested_model, "checkpoint_model": model,
                        "loss": loss_name,
                        "patient_id": patient_id, "patient_name": names[str(patient_id)],
                        "outer_test_id": test_id, "inner_val_id": val_id, "train_ids": train_ids,
                        "checkpoint_path": str(weight), "checkpoint_exists": weight.is_file(),
                    })
    return plan


def build_parser():
    parser = argparse.ArgumentParser(description='Nested CHB training: outer test is never used for training or calibration')
    parser.add_argument('--device_number', type=int, default=0, metavar='CUDA device number')
    parser.add_argument('--ch_num', type=int, default=18, metavar='number of channel')
    parser.add_argument('--model_name', type=model_display_name, choices=SUPPORTED_MODELS, default=None)
    parser.add_argument('--dataset_name', type=str, default="CHB", choices=("CHB",))
    parser.add_argument('--target_preictal_interval', type=int, default=15, metavar='how long we decide as preictal. Default set to 15 min')
    parser.add_argument('--step_preictal', type=int, default=5, metavar='step of sliding window (second)')
    parser.add_argument('--loss', choices=("auto", "BCE", "CE", "FL"), default="auto",
                        help='auto: BCE for Dual_Branch_Net single probability; CE for the four two-class models')
    parser.add_argument('--seed', type=int, default=20250830, metavar='random seed')
    parser.add_argument('--transfer_learning', type=parse_bool, default=False, metavar="whether using transfer learning")
    parser.add_argument('--lock_model', type=parse_bool, default=False, metavar="whether locking the shallow layers")
    parser.add_argument('--domain_adaptation', type=parse_bool, default=False, metavar="whether train using domain adaption")
    parser.add_argument('--position_embedding', type=parse_bool, default=True, metavar="whether train use position embedding")
    parser.add_argument('--checkpoint_dir', type=str, default=None, metavar='model save path')
    parser.add_argument('--log-interval', type=int, default=4, metavar='N')
    parser.add_argument('--to_train', type=parse_bool, default=True)
    parser.add_argument('--TestWhenTraining', type=int, default=1, metavar="whether to test when training on each epoch")
    parser.add_argument('--cuda', type=parse_bool, default=True, metavar="whether to use cuda")
    parser.add_argument("--augmentation", type=int, default=0, metavar='whether to use data augmentation')
    parser.add_argument("--using_ictal", type=int, default=0, metavar='whether to use ictal data')
    parser.add_argument('--balance', type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument('--batch_size', type=int, default=200, metavar='batchsize')
    parser.add_argument('--learning_rate', type=float, default=0.001, metavar='learning rate')  #0.001
    parser.add_argument('--test_every', type=int, default=5, metavar='N')
    parser.add_argument('--learning_rate_decay', type=float, default=0.8, metavar='N')
    parser.add_argument('--weight_decay', type=float, default=5e-4, metavar='N')  # 5e-4
    add_dual_branch_training_arguments(parser)
    parser.add_argument('--num_epochs', type=int, default=100, metavar='number of epochs')
    parser.add_argument('--early_stop_patience', type=int, default=15, metavar='N')  #15
    parser.add_argument('--use_offline_stft', type=int, default=1, metavar='0/1: read precomputed STFT features')
    parser.add_argument('--models', nargs='+', type=model_display_name, choices=SUPPORTED_MODELS)
    parser.add_argument('--patient_id', type=int, default=None)
    parser.add_argument('--patient_ids', nargs='+', type=int, default=None)
    parser.add_argument('--moving_average_length', type=int, default=9)
    parser.add_argument('--persistence_second', type=float, default=5.0,
                        help='legacy diagnostic option; training calibrates persistence on inner validation')
    parser.add_argument('--sph_second', type=float, default=300.0)
    parser.add_argument('--sop_second', type=float, default=None)
    parser.add_argument('--refractory_second', type=float, default=None)
    parser.add_argument('--th_min', type=float, default=0.05)
    parser.add_argument('--th_max', type=float, default=0.95)
    parser.add_argument('--th_step', type=float, default=0.05)
    parser.add_argument('--max_fpr_per_hour', type=float, default=0.2)
    parser.add_argument('--dual_branch_base_channels', type=int, default=None)
    parser.add_argument('--hard_negative_weight', type=float, default=0.0,
                        help='Extra BCE weight on the hardest interictal windows per batch')
    parser.add_argument('--hard_negative_fraction', type=float, default=0.25,
                        help='Fraction of interictal windows treated as hard negatives')
    parser.add_argument('--timeline_root', default=None)
    parser.add_argument('--fold_manifest', default=None)
    parser.add_argument('--resume_skip_trained', type=int, choices=(0, 1), default=1)
    parser.add_argument('--resume_patient_id', type=int, default=-1)
    parser.add_argument('--resume_test_id', type=int, default=-1)
    parser.add_argument('--resume_val_id', type=int, default=-1)
    parser.add_argument('--dry_run', action='store_true', help='list all nested splits without loading EEG or training')
    parser.add_argument('--plan_output', type=Path, help='save the split plan as JSON; existing files are preserved')
    return parser


def cli_main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        training_suffix = dual_branch_training_suffix(args)
    except ValueError as error:
        parser.error(str(error))
    if args.checkpoint_dir is None:
        experiment = experiment_name(args.sph_second, args.sop_second or args.target_preictal_interval * 60)
        requested_models = args.models or [args.model_name or "Dual_Branch_Net"]
        if any(is_dual_branch_model(model) for model in requested_models):
            experiment += "_dual_v8"
        args.checkpoint_dir = str(ROOT / "experiments" / (experiment + "_val_interictal" + training_suffix))
    configure_chb_paths(args, ROOT)
    if args.using_ictal != 0:
        raise ValueError("The revision protocol evaluates interictal and preictal windows only; use --using_ictal 0")
    if args.batch_size < 1 or args.ch_num < 1:
        raise ValueError("Batch size and channel count must be positive")
    plan = nested_training_plan(args)
    if training_suffix and any(case["checkpoint_model"] not in DUAL_BRANCH_MODELS for case in plan):
        parser.error('--regularization, --channel_mask and --auxiliary_heads 0 are only supported for Dual_Branch_Net training')
    protocols = {model: training_checkpoint_protocol(args, model)
                 for model in dict.fromkeys(case["checkpoint_model"] for case in plan)}
    if args.plan_output:
        protocol_metadata = next(iter(protocols.values())) if protocols else training_checkpoint_protocol(args)
        if any(protocol != protocol_metadata for protocol in protocols.values()):
            protocol_metadata = {"by_model": protocols}
        training_configuration = {key: getattr(args, key) for key in (
            "seed", "batch_size", "num_epochs", "learning_rate", "learning_rate_decay",
            "weight_decay", "early_stop_patience", "position_embedding", "dual_branch_base_channels")}
        if any(model in DUAL_BRANCH_MODELS for model in protocols):
            training_configuration["dual_branch_variant"] = "v8"
            training_configuration.update(dual_branch_regularization_configuration(args))
            training_configuration["channel_mask"] = dual_branch_channel_mask_configuration(args)
        args.plan_output.parent.mkdir(parents=True, exist_ok=True)
        with args.plan_output.open("x", encoding="utf-8") as stream:
            json.dump({"dataset": args.dataset_name, "protocol": protocol_metadata,
                       "data_split_manifest": (json.loads(Path(args.fold_manifest).read_text(encoding="utf-8"))
                                              if getattr(args, "fold_manifest", None) else None),
                       "training_configuration": training_configuration,
                       "expected_checkpoints": len(plan), "splits": plan}, stream, ensure_ascii=False, indent=2)
    print("Nested CHB plan: {} checkpoints ({} existing)".format(
        len(plan), sum(case["checkpoint_exists"] for case in plan)), flush=True)
    if args.dry_run:
        return 0
    require_nested_data_files(args, plan)
    gate_enabled = args.resume_test_id >= 0 and args.resume_val_id >= 0
    gate_open = not gate_enabled
    for case in plan:
        if not gate_open:
            gate_open = ((args.resume_patient_id < 0 or case["patient_id"] == args.resume_patient_id)
                         and case["outer_test_id"] == args.resume_test_id
                         and case["inner_val_id"] == args.resume_val_id)
            if not gate_open:
                continue
        if case["checkpoint_exists"]:
            if args.resume_skip_trained:
                require_matching_training_calibration(case["checkpoint_path"], protocols[case["checkpoint_model"]])
                print("[RESUME] existing checkpoint: " + case["checkpoint_path"], flush=True)
                continue
            raise FileExistsError("Existing checkpoint preserved: " + case["checkpoint_path"])
        task_args = copy.copy(args)
        task_args.patient_id = case["patient_id"]
        task_args.model_name = case["checkpoint_model"]
        task_args.use_offline_stft = int(task_args.model_name in STFT_MODELS)
        started = time.time()
        main(case["train_ids"], case["inner_val_id"], case["outer_test_id"], case["patient_name"], task_args)
        print("{} patient {} test {} val {}: {:.1f} s".format(
            case["model"], case["patient_id"], case["outer_test_id"], case["inner_val_id"],
            time.time() - started), flush=True)
        if task_args.cuda:
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(cli_main())

