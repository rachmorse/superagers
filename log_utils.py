"""Logging setup and run log files shared by all scripts.

Each script calls setup_logging once at the start of main(). Every file gets its own logger with
logging.getLogger(__name__).
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from config import LOG_ROOT

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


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
    """Send log messages to the terminal and also to log_file if one is given.

    Args:
        log_file: File to also write log messages to.
        debug: Show debug messages from the script being run if True.
    """
    # stdout keeps log lines in order with print output
    handlers: List[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, datefmt=DATE_FORMAT, handlers=handlers, force=True)

    # Only the script being run shows debug messages. Libraries such as matplotlib stay at INFO.
    if debug:
        logging.getLogger("__main__").setLevel(logging.DEBUG)
