#!/usr/bin/env python3
"""Run the fMRI pipeline: extract ROI timeseries and compute functional connectivity."""

import sys
from pathlib import Path
from typing import List, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_utils import run_pipeline

ATLAS: Literal["schaefer200", "schaefer400"] = "schaefer200"
TEST_SUBJECT: Optional[str] = None  # Run only this subject (e.g., "sub-1014")
DEBUG: bool = False  # Show debug messages from the step scripts

SCRIPTS: List[str] = [
    "01_extract_subjects_timeseries.py",
    "02_compute_subject_functional_connectivity.py",
]


def main() -> None:
    """Run each fMRI script in order, stop at the first failure, and print the summary of all scripts."""
    run_pipeline(
        __file__,
        SCRIPTS,
        atlas=ATLAS,
        test_subject=TEST_SUBJECT,
        debug=DEBUG,
        name="fMRI",
        log_name="fmri",
        stop_on_failure=True,  # Connectivity depends on the timeseries
        summary=True,
    )


if __name__ == "__main__":
    main()
