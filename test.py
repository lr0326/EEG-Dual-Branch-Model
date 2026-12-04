"""Test CHB-MIT seizure prediction models.

Evaluates trained models on CHB-MIT patient data with nested cross-validation.
Generates performance metrics, calibration curves, and alarm statistics.

Usage:
    python test.py --patient_id 1 --models Dual_Branch_Net --batch_size 16
"""

from EEG_eval.revision_cli import run_cli


def main(argv=None):
    return run_cli("CHB", argv, default_interictal_source="val_interictal")


if __name__ == "__main__":
    raise SystemExit(main())
