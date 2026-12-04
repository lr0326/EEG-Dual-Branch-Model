"""Dual_Branch_Net training with training-accuracy early stopping and validation checkpoints."""

import math
from copy import copy

import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F

from EEG_eval.prediction_protocol import DUAL_BRANCH_MODELS, canonical_model_name
from EEG_eval.validation_calibration import training_checkpoint_protocol
from EEG_trainer.trainer import Trainer


def add_dual_branch_training_arguments(parser):
    parser.add_argument('--regularization', choices=('none', 'l1', 'l2'),
                        help='Dual_Branch_Net parameter regularization; omit to use AdamW weight decay')
    parser.add_argument('--reg_strength', type=float,
                        help='Dual_Branch_Net L1/L2 coefficient, required for l1 and l2')
    parser.add_argument('--channel_mask', type=int, choices=(0, 1), default=0,
                        help='Dual_Branch_Net training-only paired EEG/STFT channel masking (0=off, 1=on)')
    parser.add_argument('--auxiliary_heads', type=int, choices=(0, 1), default=1,
                        help='Dual_Branch_Net auxiliary head training and consistency loss (0=off, 1=on)')


def dual_branch_regularization_configuration(args):
    mode = getattr(args, 'regularization', None)
    strength = getattr(args, 'reg_strength', None)
    if mode in ('l1', 'l2'):
        if strength is None or not math.isfinite(strength) or strength <= 0:
            raise ValueError('--reg_strength must be finite and positive for L1/L2 regularization')
    elif strength is not None:
        raise ValueError('--reg_strength requires --regularization l1 or l2')
    elif mode not in (None, 'none'):
        raise ValueError('Dual_Branch_Net regularization must be none, l1 or l2')
    return {'regularization': mode or 'adamw', 'reg_strength': strength or 0.0,
            'weight_decay': args.weight_decay if mode is None else 0.0}


def dual_branch_channel_mask_configuration(args):
    if not getattr(args, 'channel_mask', 0):
        return {'enabled': False}
    minimum, maximum = (1, 1) if args.dataset_name == 'CHB' else (2, 4)
    return {'enabled': True, 'probability': 0.3, 'min_channels': minimum, 'max_channels': maximum}


def dual_branch_training_suffix(args):
    config = dual_branch_regularization_configuration(args)
    mode = config['regularization']
    masking = '_channel_mask' if getattr(args, 'channel_mask', 0) else ''
    auxiliary = '' if getattr(args, 'auxiliary_heads', 1) else '_no_aux'
    if mode == 'adamw':
        return masking + auxiliary
    if mode == 'none':
        return '_reg_none' + masking + auxiliary
    return f"_reg_{mode}_{config['reg_strength']}{masking}{auxiliary}"


def checkpoint_training_protocol(args, model_name=None):
    model_name = canonical_model_name(model_name)
    protocol = training_checkpoint_protocol(args, model_name)
    if model_name in DUAL_BRANCH_MODELS:
        protocol['architecture_version'] = 8
        protocol['branch_mode'] = 'both'
        if getattr(args, 'regularization', None) is not None:
            protocol['parameter_regularization'] = dual_branch_regularization_configuration(args)
        if getattr(args, 'channel_mask', 0):
            protocol['channel_mask'] = dual_branch_channel_mask_configuration(args)
        if not getattr(args, 'auxiliary_heads', 1):
            protocol['auxiliary_heads'] = False
    return protocol


class DualBranchTrainer(Trainer):
    def __init__(self, model, loss, source_train_loader, target_test_loader, args):
        self.regularization = dual_branch_regularization_configuration(args)
        mode = self.regularization['regularization']
        if mode != 'adamw':
            args = copy(args)
            args.weight_decay = self.regularization['weight_decay']
        self.model, self.loss, self.args = model, loss, args
        self.source_train_loader = source_train_loader
        self.target_test_loader = target_test_loader
        self.use_auxiliary_heads = bool(getattr(args, 'auxiliary_heads', 1))
        if not self.use_auxiliary_heads:
            for name in ('time_head', 'freq_head'):
                head = getattr(model, name, None)
                if head is not None:
                    head.requires_grad_(False)
        trainable = (param for param in model.parameters() if param.requires_grad)
        self.optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
        self.history = []
        self.best_epoch = None
        self.best_metrics = None
        self.hard_negative_weight = float(getattr(args, 'hard_negative_weight', 1.0))
        self.hard_negative_fraction = float(getattr(args, 'hard_negative_fraction', 0.25))
        self.channel_mask = dual_branch_channel_mask_configuration(args)
        self._channel_mask_rng = None
        if self.channel_mask['enabled']:
            self._channel_mask_rng = torch.Generator(device='cpu').manual_seed(args.seed)
        self._regularized_weights = ()
        if mode in ('l1', 'l2'):
            layer_types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d,
                           nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)
            self._regularized_weights = tuple(dict.fromkeys(
                layer.weight for layer in model.modules()
                if isinstance(layer, layer_types) and layer.weight.requires_grad))

    def _logits(self, data):
        data = self._prepare_input(data)
        if not isinstance(data, (tuple, list)):
            raise ValueError('Dual_Branch_Net training requires paired EEG/STFT inputs')
        if self.use_auxiliary_heads:
            return self.model.forward_logits(*data)
        return self.model.forward_logits(*data, include_auxiliary=False)

    def _hard_negative_loss(self, output, labels):
        negatives = output[labels <= 0]
        if len(negatives) == 0 or self.hard_negative_weight <= 0:
            return output.new_zeros(())
        take = max(1, int(math.ceil(self.hard_negative_fraction * len(negatives))))
        hardest = torch.topk(negatives.reshape(-1), take).values
        return self.hard_negative_weight * F.binary_cross_entropy_with_logits(hardest, torch.zeros_like(hardest))

    def _regularization_penalty(self):
        strength = self.regularization['reg_strength']
        if self.regularization['regularization'] == 'l1':
            return strength * sum(weight.abs().sum() for weight in self._regularized_weights)
        return 0.5 * strength * sum(weight.square().sum() for weight in self._regularized_weights)

    def _mask_training_channels(self, data):
        raw, stft = data
        batch_size, channels = raw.shape[0], raw.shape[-2]
        if channels <= 1:
            return data

        rng = self._channel_mask_rng
        maximum = min(self.channel_mask['max_channels'], channels - 1)
        minimum = min(self.channel_mask['min_channels'], maximum)
        selected = torch.rand(batch_size, generator=rng) < self.channel_mask['probability']
        counts = torch.randint(minimum, maximum + 1, (batch_size,), generator=rng)
        indices = torch.rand(batch_size, channels, generator=rng).topk(maximum, dim=1).indices
        drop = selected[:, None] & (torch.arange(maximum) < counts[:, None])
        mask = torch.zeros(batch_size, channels, dtype=torch.bool).scatter_(1, indices, drop).to(raw.device)

        raw_mask = mask[:, :, None]
        stft_mask = mask[:, :, None, None]
        if raw.ndim == 4:
            raw_mask = raw_mask.unsqueeze(1)
        if stft.ndim == 5:
            stft_mask = stft_mask.unsqueeze(1)
        return raw.masked_fill(raw_mask, 0), stft.masked_fill(stft_mask, 0)

    def _train_epoch(self):
        self.model.train()
        total_loss = 0.0
        total_reg_loss = 0.0
        targets, scores = [], []
        for data, target in self.source_train_loader:
            data, target = self._move_to_device(data, target)
            if self._channel_mask_rng is not None:
                data = self._mask_training_channels(data)
            labels = target.reshape(-1, 1).float()
            smooth_labels = labels * 0.98 + 0.01
            self.optimizer.zero_grad(set_to_none=True)
            output, auxiliary, _ = self._logits(data)
            loss = F.binary_cross_entropy_with_logits(output, smooth_labels)
            if auxiliary:
                loss = loss + 0.1 * sum(F.binary_cross_entropy_with_logits(value, smooth_labels)
                                        for value in auxiliary)
            if len(auxiliary) == 2:
                loss = loss + 0.05 * F.mse_loss(torch.sigmoid(auxiliary[0]), torch.sigmoid(auxiliary[1]))
            loss = loss + self._hard_negative_loss(output, labels)
            if self._regularized_weights:
                penalty = self._regularization_penalty()
                loss = loss + penalty
                total_reg_loss += penalty.detach() * len(labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Dual_Branch_Net training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            targets.append(labels.flatten())
            scores.append(output.detach().flatten())

        if not targets:
            raise ValueError("Training loader is empty")
        labels = torch.cat(targets).cpu().numpy()
        logits = torch.cat(scores).cpu().numpy()
        accuracy = float(((logits > 0) == (labels > 0)).mean())
        auc = float(roc_auc_score(labels, logits)) if labels.min() != labels.max() else None
        return total_loss / len(labels), accuracy, auc, float(total_reg_loss) / len(labels)

    @torch.no_grad()
    def validate(self):
        was_training = self.model.training
        self.model.eval()
        targets, scores = [], []
        try:
            for data, target in self.target_test_loader:
                data, target = self._move_to_device(data, target)
                output, _, _ = self._logits(data)
                targets.append(target.flatten().cpu())
                scores.append(output.flatten().cpu())
        finally:
            self.model.train(was_training)
        if not targets:
            raise ValueError("Inner validation is empty")
        labels = torch.cat(targets).float()
        logits = torch.cat(scores)
        if not torch.isfinite(logits).all() or set(labels.tolist()) != {0.0, 1.0}:
            raise ValueError("Validation needs finite logits and both classes")

        positive = labels > 0
        predicted = logits > 0
        tp = int((positive & predicted).sum())
        fn = int((positive & ~predicted).sum())
        tn = int((~positive & ~predicted).sum())
        fp = int((~positive & predicted).sum())
        losses = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        return {"tp": tp, "fn": fn, "tn": tn, "fp": fp,
                "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
                "f1": 2 * tp / (2 * tp + fp + fn), "accuracy": (tp + tn) / len(labels),
                "auc": float(roc_auc_score(labels.numpy(), logits.numpy())),
                "balanced_bce": float((losses[positive].mean() + losses[~positive].mean()) / 2)}

    def _report_epoch(self, row):
        train_auc = "N/A" if row["train_auc"] is None else f"{row['train_auc']:.6f}"
        val = row["validation"]
        print(
            f"epoch {row['epoch']} | train: acc {row['train_accuracy']:.2%} | AUC {train_auc}"
            f" | loss {row['train_loss']:.4f} | lr {row['learning_rate']:.6g}"
            f" | best {row['best_epoch']} | patience {row['patience']}/{self.args.early_stop_patience}\n"
            f"          val: acc {val['accuracy']:.2%} | AUC {val['auc']:.6f}"
            f" | TP {val['tp']} | FN {val['fn']} | TN {val['tn']} | FP {val['fp']}"
            f" | sen {val['sensitivity']:.2%} | spe {val['specificity']:.2%} | F1 {val['f1']:.4f}"
            f" | loss {val['balanced_bce']:.4f}",
            flush=True,
        )

    def alarm_metrics(self):
        return None

    def epoch_priority(self, metrics, alarms):
        return metrics["auc"], -metrics["balanced_bce"]

    def train(self):
        epochs = self.args.num_epochs
        patience_limit = self.args.early_stop_patience
        if epochs < 1 or patience_limit < 1:
            raise ValueError("Epochs and patience must be positive")

        warmup = min(3, max(1, epochs // 10))
        best_train_accuracy, stale = -math.inf, 0
        best_validation_key = None
        best_validation, best_stalled = None, None
        train_acc_list, train_loss_list = [], []
        for epoch in range(epochs):
            if epoch < warmup:
                factor = (epoch + 1) / warmup
            else:
                progress = (epoch - warmup) / max(1, epochs - warmup - 1)
                factor = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress))
            learning_rate = self.args.learning_rate * factor
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate

            loss, accuracy, auc, reg_loss = self._train_epoch()
            validation = self.validate()
            if accuracy > best_train_accuracy:
                best_train_accuracy = accuracy
                stale = 0
                best_stalled = None
            else:
                stale += 1

            validation_key = self.epoch_priority(validation, None)
            improved_validation = best_validation_key is None or validation_key > best_validation_key
            stalled_loss = best_stalled[1]["balanced_bce"] if best_stalled is not None else math.inf
            improved_stalled = stale > 0 and validation["balanced_bce"] < stalled_loss
            if improved_validation or improved_stalled:
                weights = {name: value.detach().cpu().clone()
                           for name, value in self.model.state_dict().items()}
                checkpoint = (epoch + 1, dict(validation), weights)
                if improved_validation:
                    best_validation_key = validation_key
                    best_validation = checkpoint
                if improved_stalled:
                    best_stalled = checkpoint

            stop_early = stale >= patience_limit
            if best_stalled is not None and (stop_early or epoch + 1 < epochs):
                self.best_epoch, self.best_metrics, best_state = best_stalled
            else:
                self.best_epoch, self.best_metrics, best_state = best_validation

            row = {"epoch": epoch + 1, "train_loss": loss, "train_reg_loss": reg_loss,
                   "train_accuracy": accuracy, "train_auc": auc,
                   "validation": validation, "alarm": None, "learning_rate": learning_rate,
                   "best_epoch": self.best_epoch, "patience": stale}
            self.history.append(row)
            self._report_epoch(row)
            train_acc_list.append(accuracy)
            train_loss_list.append(loss)
            if stop_early:
                print(f"Early stopping at epoch {epoch + 1} after {stale} epochs without a new best train acc",
                      flush=True)
                break

        self.model.load_state_dict(best_state, strict=True)
        self.model.eval()
        print(f"Restored epoch {self.best_epoch} (val AUC {self.best_metrics['auc']:.6f}"
              f" | loss {self.best_metrics['balanced_bce']:.4f})", flush=True)
        return self.model, train_acc_list, train_loss_list
