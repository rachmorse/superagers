#!/usr/bin/env python3
"""Run the masks pipeline: transform the Schaefer and subcortical atlases into native T1, DWI, and BOLD space."""

import sys
from pathlib import Path
from typing import List, Literal, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_utils import run_pipeline

ATLAS: Literal["schaefer200", "schaefer400"] = "schaefer200"
TEST_SUBJECT: Optional[str] = None  # Run only this subject (e.g., "sub-1014")
DEBUG: bool = False  # Show debug messages from the step scripts

SCRIPTS: List[str] = [
    "01_fsaverage_to_t1.py",
    "02_subcortical_to_t1.py",
    "03_combine_t1_atlases.py",
    "04_t1_to_dwi_bold.py",
]
if ATLAS != "schaefer200":
    SCRIPTS.remove("02_subcortical_to_t1.py")


def main() -> None:
    """Run each masks script in order and print the summary of all scripts."""
    run_pipeline(
        __file__,
        SCRIPTS,
        atlas=ATLAS,
        test_subject=TEST_SUBJECT,
        debug=DEBUG,
        name="masks",
        log_name="fsaverage",
        stop_on_failure=False,
        summary=True,
    )


if __name__ == "__main__":
    main()
