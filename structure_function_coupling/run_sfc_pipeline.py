#!/usr/bin/env python3
"""Run the structure-function coupling pipeline: split the group matrices per subject and compute coupling."""

import sys
from pathlib import Path
from typing import List, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_utils import run_pipeline

ATLAS: Literal["schaefer200", "schaefer400"] = "schaefer200"
TEST_SUBJECT: Optional[str] = None  # Run only this subject (e.g., "sub-1014")
DEBUG: bool = False  # Show debug messages from the step scripts

SCRIPTS: List[str] = [
    "01_convert_to_individual_matrix.py",
    "02_structural_functional_coupling.py",
]


def main() -> None:
    """Run each coupling script in order, stop at the first failure, and print the summary of all scripts."""
    run_pipeline(
        __file__,
        SCRIPTS,
        atlas=ATLAS,
        test_subject=TEST_SUBJECT,
        debug=DEBUG,
        name="structure-function coupling",
        log_name="sfc",
        stop_on_failure=True,  # Coupling needs the individual matrices
        summary=True,
    )


if __name__ == "__main__":
    main()
