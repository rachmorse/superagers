"""Logging setup and run log files shared by all scripts.

Each script calls setup_logging once at the start of main(). Every file gets its own logger with
logging.getLogger(__name__).
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, TextIO

from config import LOG_ROOT

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class _Tee:
    """Write to a terminal stream and a log file at the same time."""

    def __init__(self, stream: TextIO, log_file: TextIO) -> None:
        self.stream = stream
        self.log_file = log_file

    def write(self, text: str) -> int:
        self.stream.write(text)
        self.log_file.write(text)
        self.log_file.flush()
        return len(text)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def __getattr__(self, name: str) -> Any:
        # Anything else (e.g., isatty, encoding) comes from the terminal stream
        return getattr(self.stream, name)


def run_log_path(script: str, name: str, atlas: Optional[str], test_subject: Optional[str] = None) -> Path:
    """Get a new log file for one run in LOG_ROOT / <folder with script>.

    Args:
        script: Path to the script being run (usually __file__).
        name: Start of the log file name (e.g., "fmri").
        atlas: Atlas the run uses (None if the script does not use one).
        test_subject: Subject of a test run. Added to the file name if set.

    Returns:
        Path to the log file (e.g., logs/fmri_analysis/fmri_schaefer200_sub-1014_20261130_1554.out).
    """
    log_dir = LOG_ROOT / Path(script).resolve().parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    parts = [name, atlas, test_subject, datetime.now().strftime("%Y%m%d_%H%M")]
    return log_dir / ("_".join(part for part in parts if part) + ".out")


def setup_logging(log_file: Optional[Path] = None, debug: bool = False) -> None:
    """Send log messages to the terminal and also copy all output to log_file if one is given.

    Scripts not run by run_pipeline pass a log_file. Their log then holds the same output as a pipeline log.

    Args:
        log_file: File to also write the prints, log messages, and tracebacks to.
        debug: Show debug messages from the script being run if True.
    """
    if log_file:
        log = log_file.open("a")
        sys.stdout = _Tee(sys.stdout, log)
        sys.stderr = _Tee(sys.stderr, log)

    # stdout keeps log lines in order with print output
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    # Only the script being run shows debug messages. Libraries such as matplotlib stay at INFO.
    if debug:
        logging.getLogger("__main__").setLevel(logging.DEBUG)
