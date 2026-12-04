# -*- coding: utf-8 -*-
"""Prepare HH data with SPH=300 s, SOP=900 s, 5 s clips and 5 s steps.

Run from the project root:
    python EEG_preprocess/hh_preprocess.py
    python EEG_preprocess/hh_preprocess.py --audit_only

Outputs: <HH data root>/<patient>/15min_5step_<channels>ch_sph300s/
Raw preictal arrays, paired STFT arrays, receipts and verified timelines use the
shared implementation in scripts.prepare_hh_prediction_data. Original negative
arrays are referenced without changing their fold membership.
"""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None):
    from scripts.prepare_hh_prediction_data import main as prepare_main

    arguments = list(sys.argv[1:] if argv is None else argv)
    # Match the policies already used for the confirmed HH cohort. Explicit
    # command-line arguments can override either policy.
    return prepare_main([
        "--short_record_policy", "complete", "--cluster_policy", "first",
        *arguments,
    ])


if __name__ == "__main__":
    raise SystemExit(main())
