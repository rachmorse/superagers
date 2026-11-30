"""Supplementary table of head motion at baseline and follow-up by superager group."""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyses"))
from demographics_table import SECTIONS, format_p_value, load_data, split_groups, summary_row

from config import DATA_DIR, FRAMEWISE_DISPL, SESSIONS, cohort_from_id, resting_native_dir

OUTPUT_CSV = DATA_DIR / "motion_table.csv"

# Rows per timepoint: (label, column stem)
MOTION_ROWS = [
    ("Mean framewise displacement (mm)", "mean_fd"),
    ("Volumes scrubbed (%)", "pct_scrubbed"),
]
GROUP_LABELS = {"Whole cohort": "Whole cohort", "Non-superager": "Non-superagers", "Superager": "Superagers"}


def native_t1_dir(sub: str, ses: str) -> Path:
    """Return the resting-state native T1 folder for a subject/session.

    Args:
        sub: Cleaned subject ID.
        ses: Session label (e.g., 'ses-01').

    Returns:
        Folder holding framewise_displ.txt and the scrubbing JSON.
    """
    return resting_native_dir(f"sub-{sub}", ses, cohort_from_id(sub))


def motion(sub: str, ses: str) -> tuple[float, float]:
    """Get mean FD and percentage of scrubbed volumes (FD > 0.5 mm).

    Args:
        sub: Cleaned subject ID.
        ses: Session label (e.g., 'ses-01').

    Returns:
        Mean FD (mm) and percentage of volumes scrubbed.
    """
    d = native_t1_dir(sub, ses)
    fd = pd.read_csv(d / FRAMEWISE_DISPL)["FramewiseDisplacement"]
    scrub = json.loads(next(d.glob("*scrubbed*.json")).read_text())
    return fd.mean(), scrub["NumFramesScrubbed"] / scrub["TotalFrames"] * 100


def load_motion_data() -> pd.DataFrame:
    """Add head motion measures to the final analysis sample.

    Returns:
        Per-subject table from load_data with mean_fd and pct_scrubbed _1/_2 columns.
    """
    df = load_data()
    for ses in SESSIONS:
        tp = ses[-1]
        df[f"mean_fd_{tp}"], df[f"pct_scrubbed_{tp}"] = zip(*[motion(s, ses) for s in df.index])
    return df


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the head motion table.

    Args:
        df: Per-subject table from load_motion_data.

    Returns:
        Table with whole cohort and group columns (n in headers) and p-values.
    """
    groups = split_groups(df)
    rows = []
    for tp, section in SECTIONS.items():
        rows.append({"Variable": section})
        rows += [summary_row(groups, label, f"{stem}_{tp}", "sd", True) for label, stem in MOTION_ROWS]

    table = pd.DataFrame(rows)[["Variable", *groups, "p_value"]]
    table["p_value"] = table["p_value"].map(format_p_value)
    headers = {g: f"{GROUP_LABELS[g]} (n={len(d)})" for g, d in groups.items()}
    return table.fillna("").rename(columns={**headers, "p_value": "p-value"})


def main() -> None:
    """Build, print, and save the head motion table."""
    table = build_table(load_motion_data())
    print(table.to_string(index=False))
    table.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
