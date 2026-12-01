"""Helpers shared by the pipeline scripts.

The run_*_pipeline.py scripts run their step scripts with run_pipeline. Each step script records its success/failure
counts per cohort and session, and the run_*_pipeline.py script prints them as one summary at the end of the run.
"""

import datetime
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import ATLAS
from log_utils import run_log_path, setup_logging

logger = logging.getLogger(__name__)


def run_script(script_path: Path, log_path: Path) -> Tuple[int, str]:
    """Run a script and append stdout/stderr to the shared log.

    Args:
        script_path: Path to the script to run.
        log_path: Path to the log file to append output to.

    Returns:
        The script's exit code (1 if the script was not found) and its name or error message.
    """
    if not script_path.exists():
        msg = f"Script not found: {script_path}"
        logger.error(msg)
        return 1, msg

    print(f"Running {script_path.name}...")
    with log_path.open("a") as log_file:
        log_file.write(f"=== START {script_path.name} ===\n")
        log_file.flush()  # Write the START line before the script's output
        result = subprocess.run(
            [sys.executable, "-u", str(script_path)],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log_file.write(f"=== END {script_path.name} (exit {result.returncode}) ===\n\n")

    if result.returncode == 0:
        print(f"Successfully completed {script_path.name}")
    else:
        logger.error(f"{script_path.name} failed with exit code {result.returncode}")

    print("-" * 30)
    return result.returncode, script_path.name


class StepError(Exception):
    """A command run by run_step failed. The message holds the step description and the command's error output."""


def run_step(cmd: List[str], description: str) -> None:
    """Run a command and raise StepError with its error output if it fails.

    The caller logs the error because it knows the subject and session.

    Args:
        cmd: Command to run.
        description: What the command does, for the error message (e.g., "in mri_binarize").

    Raises:
        StepError: If the command fails.
    """
    try:
        subprocess.run(cmd, check=True, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        raise StepError(f"{description}: {e.stderr.strip()}") from e


def summary_path(script: str, atlas: str) -> Path:
    """Get the run summary file for the pipeline folder a script belongs to.

    Args:
        script: Path to any script in the pipeline folder (usually __file__).
        atlas: Atlas the run uses.

    Returns:
        Path to the summary file, one per pipeline folder and atlas.
    """
    return Path(script).resolve().parent / "pipeline_summaries" / f"pipeline_summary_{atlas}.jsonl"


def summary_entry(
    script: str, cohort: str, session: str, n_successful: int, failed: List[str], *, step: str = ""
) -> Dict[str, Any]:
    """Build the success/failure counts for one cohort and session of a script.

    Args:
        script: Path to the script reporting the results (usually __file__).
        cohort: Cohort processed.
        session: Session processed.
        n_successful: Number of subjects processed successfully.
        failed: IDs of subjects that failed.
        step: Optional sub-step label (e.g., DWI or BOLD).

    Returns:
        The counts for one line of the summary.
    """
    return {
        "script": Path(script).name,
        "cohort": cohort,
        "session": session,
        "step": step,
        "n_successful": n_successful,
        "failed": list(failed),
    }


def record_summary(
    script: str, cohort: str, session: str, n_successful: int, failed: List[str], *, step: str = ""
) -> None:
    """Record the success/failure counts for one cohort and session of a pipeline step script.

    Standalone scripts keep their counts in memory with summary_entry instead.

    Args:
        script: Path to the script reporting the results (usually __file__).
        cohort: Cohort processed.
        session: Session processed.
        n_successful: Number of subjects processed successfully.
        failed: IDs of subjects that failed.
        step: Optional sub-step label (e.g., DWI or BOLD).
    """
    entry = summary_entry(script, cohort, session, n_successful, failed, step=step)
    path = summary_path(script, ATLAS)
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def format_summary(script: str, atlas: str) -> str:
    """Build the end-of-pipeline summary from the recorded script results.

    Args:
        script: Path to the run_*_pipeline.py script (usually __file__).
        atlas: Atlas the run used.

    Returns:
        The summary text.
    """
    path = summary_path(script, atlas)
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    return summary_text(entries, atlas)


def summary_text(entries: List[Dict[str, Any]], atlas: Optional[str]) -> str:
    """Build the summary text from the success/failure counts.

    Args:
        entries: Counts from summary_entry, in the order to list them.
        atlas: Atlas the run used (None if the script does not use one).

    Returns:
        The summary text.
    """
    lines = ["", "=" * 60, f"PIPELINE SUMMARY ({atlas})" if atlas else "PIPELINE SUMMARY", "=" * 60]
    if not entries:
        lines.append("No results recorded (no subjects needed processing).")
        return "\n".join(lines)

    current_script = None
    total_successful = 0
    total_failed = 0
    for e in entries:
        if e["script"] != current_script:
            current_script = e["script"]
            lines.append(f"\n{current_script}")
        label = f"{e['cohort']} {e['session']}" + (f" {e['step']}" if e["step"] else "")
        lines.append(f"  {label}: {e['n_successful']} successful, {len(e['failed'])} failed")
        if e["failed"]:
            lines.append(f"    Failed: {', '.join(e['failed'])}")
        total_successful += e["n_successful"]
        total_failed += len(e["failed"])

    lines.append(f"\nTotal across all scripts: {total_successful} successful, {total_failed} failed")
    lines.append("=" * 60)
    return "\n".join(lines)


def run_pipeline(
    pipeline_script: str,
    scripts: List[str],
    *,
    atlas: str,
    test_subject: Optional[str],
    name: str,
    log_name: str,
    stop_on_failure: bool,
    summary: bool = False,
    debug: bool = False,
) -> None:
    """Run each step script of a pipeline in order and print the failures and total time.

    Args:
        pipeline_script: Path to the run_*_pipeline.py script (usually __file__).
        scripts: Step scripts in the pipeline folder, in the order to run them.
        atlas: Atlas the run uses.
        test_subject: Subject to run alone, or None for all subjects.
        name: Pipeline name for the start message (e.g., "fMRI").
        log_name: Start of the log file name (e.g., "fmri").
        stop_on_failure: Stop at the first failed script if True.
        summary: Print the recorded subject counts at the end and add them to the log if True.
        debug: Show debug messages from the step scripts if True.
    """
    setup_logging(debug=debug)

    # Make the step scripts use the ATLAS, TEST_SUBJECT, and DEBUG set in the pipeline script
    os.environ["ATLAS"] = atlas
    os.environ["DEBUG"] = "1" if debug else "0"
    if test_subject:
        os.environ["TEST_SUBJECT"] = test_subject
    else:
        os.environ.pop("TEST_SUBJECT", None)

    base_dir = Path(pipeline_script).resolve().parent
    log_path = run_log_path(pipeline_script, log_name, atlas, test_subject)

    # Clear results from any previous run to keep the summary to this run
    if summary:
        summary_path(pipeline_script, atlas).unlink(missing_ok=True)

    start_time = datetime.datetime.now()
    print(f"Starting {atlas} {name} pipeline at {start_time}" + (f" for {test_subject} only" if test_subject else ""))
    print(f"Log: {log_path}")

    failures: List[str] = []
    for script in scripts:
        exit_code, script_name = run_script(base_dir / script, log_path)
        if exit_code != 0:
            failures.append(f"{script_name} (exit {exit_code})")
            if stop_on_failure:
                break

    if failures:
        print("Completed with failures:")
        for item in failures:
            print(f"  - {item}")
    else:
        print("All scripts completed successfully.")

    # Print the summary and add it to the end of the log to keep it from being buried in the per-subject output
    if summary:
        text = format_summary(pipeline_script, atlas)
        print(text)
        with log_path.open("a") as log_file:
            log_file.write(text + "\n")

    end_time = datetime.datetime.now()
    hours = (end_time - start_time).total_seconds() / 3600
    print(f"Completed at {end_time}")
    print(f"Total time: {hours:.2f} hours")
