"""Shared evaluation options; dataset defaults remain explicit."""

import argparse
import os
from pathlib import Path

from EEG_eval.data_configuration import configure_prediction_paths, experiment_name
from EEG_eval.prediction_protocol import SUPPORTED_MODELS, is_dual_branch_model, model_display_name




def parse_bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected a boolean value (true/false or 1/0)")



def run_cli(dataset, argv=None, dataset_cache_factory=None, *, default_interictal_source="legacy"):
    """Run the agreed causal protocol for every requested patient/checkpoint."""
    from EEG_eval.revision_runner import run_revision

    project_root = str(Path(__file__).resolve().parents[1])
    is_chb = dataset == "CHB"
    parser = argparse.ArgumentParser(
        description="Causal, source-time-aware {} prediction evaluation".format(dataset)
    )
    parser.add_argument('--patient_id', type=int, default=None)
    parser.add_argument('--patient_ids', type=int, nargs='+', default=None,
                        help='default: the configured CHB cohort, or HH patients 1 2 3 4 5 6')
    parser.add_argument('--models', nargs='+', type=model_display_name, choices=SUPPORTED_MODELS, default=None,
                        help='default: Dual_Branch_Net')
    parser.add_argument('--model_name', type=model_display_name, choices=SUPPORTED_MODELS, default=None,
                        help='evaluate a single model; use --models for several')
    parser.add_argument('--dataset_name', type=str, default=dataset, choices=(dataset,))
    parser.add_argument('--ch_num', type=int, default=18 if is_chb else 0)
    parser.add_argument('--description', type=str, default="reviewer_revision")
    parser.add_argument('--checkpoint_dir', default=None)
    parser.add_argument('--timeline_root', default=None)
    parser.add_argument('--interictal_source', choices=('val_interictal', 'legacy'), default=default_interictal_source,
                        help='val_interictal uses ordered 15-minute segments and calibrates each checkpoint separately')
    parser.add_argument('--revision_output_dir',
                        default=os.path.join(project_root, "evaluation", "runs"))
    parser.add_argument('--save_plots', action='store_true',
                        help='save one outer-test timeline PNG per evaluated checkpoint')
    parser.add_argument('--score_cache_dir',
                        default=os.path.join(project_root, "evaluation", "score_cache"))
    parser.add_argument('--target_preictal_interval', type=int, default=15)
    parser.add_argument('--step_preictal', type=int, default=5)
    parser.add_argument('--device_number', type=int, default=0)
    parser.add_argument('--position_embedding', type=parse_bool, default=is_chb)
    parser.add_argument('--using_cuda', type=parse_bool, default=True)
    parser.add_argument('--batch_size', type=int, default=200 if is_chb else 16)
    parser.add_argument('--cpu_threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20221110 if is_chb else 20250830)
    parser.add_argument('--moving_average_length', type=int, default=9 if is_chb else 15)
    parser.add_argument('--persistence_second', type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--sph_second', type=float, default=300.0)
    parser.add_argument('--sop_second', type=float, default=None)
    parser.add_argument('--refractory_second', type=float, default=None)
    parser.add_argument('--th_min', type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--th_max', type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--th_step', type=float, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--max_fpr_per_hour', type=float, default=0.2)
    parser.add_argument('--bootstrap_iterations', type=int, default=10000)
    parser.add_argument('--run_id', type=str, default=None)
    # Reject fixed alarm overrides with an explanation for historical commands.
    parser.add_argument('--threshold', type=float, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--auto_threshold', type=int, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--use_offline_stft', type=int, default=1,
                        help=argparse.SUPPRESS)
    parser.add_argument('--tw0', type=float, default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument('--fold_manifest', default=None, help='prepared SPH/SOP fold manifest for the selected dataset')
    args = parser.parse_args(argv)
    for name in ("persistence_second", "th_min", "th_max", "th_step", "threshold", "auto_threshold"):
        if getattr(args, name) is not None:
            parser.error(f"--{name} cannot override joint alarm calibration on the inner validation fold")
    if default_interictal_source == args.interictal_source == "val_interictal":
        if args.checkpoint_dir is None:
            models = args.models or [args.model_name or "Dual_Branch_Net"]
            sop = args.sop_second or args.target_preictal_interval * 60
            experiment = experiment_name(args.sph_second, sop, dataset)
            if any(is_dual_branch_model(name) for name in models):
                experiment += "_dual_v8"
            args.checkpoint_dir = os.path.join(project_root, "experiments", experiment + "_val_interictal")
        if args.models is None and args.model_name is None:
            args.models = ["Dual_Branch_Net"]
    configure_prediction_paths(args, project_root)
    if args.models is not None and args.model_name is not None:
        parser.error('use either --models or --model_name, not both')
    if args.cpu_threads < 1:
        parser.error('--cpu_threads must be positive')
    if dataset_cache_factory is not None:
        return run_revision(args, dataset_cache_factory=dataset_cache_factory)
    return run_revision(args)


