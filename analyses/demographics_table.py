"""Sample characteristics table at baseline and follow-up by superager group."""

import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, SUBJECTS, SUPERAGER_CSV

RAW_DIR = DATA_DIR / "raw"
OUTPUT_CSV = DATA_DIR / "demographics_table.csv"  # For results.Rmd
P_FLOOR = 1e-4  # Smaller p-values are shown as <0.0001
SECTIONS = {"1": "Baseline", "2": "Follow-up"}  # Timepoint -> table section

# MMSE sources per timepoint: (raw file, ID column, MMSE column)
MMSE_FILES = {
    "1": [
        ("bbhi senior data.xlsx", "ID", "MMSE"),
        ("BBHI Data Timept1 NPS.csv", "id", "w1_mmse"),
    ],
    "2": [
        ("BBHI Data Timept2 NPS.csv", "id", "mmse"),
        ("Ministerio2024Wave2_DATA_2026-01-20_1245.csv", "record_id_np_w2", "mmse_w2"),
    ],
}

# Rows per timepoint, grouped by subsection: (label, column stem, format, run t-test)
# Stems get _1/_2 appended per timepoint
TIMEPOINT_SUBSECTIONS = {
    "Cognition": [
        ("MMSE", "mmse", "sd", True),
        ("RAVLT delayed recall†", "delayed_recall_raw", "sd", True),
        ("Trail Making Test B (seconds)†", "tmt_b_raw", "sd", True),
        ("Semantic fluency†", "sem_fluency_raw", "sd", True),
        ("Backward digit span†", "inverse_digits_raw", "sd", True),
    ],
}


def clean_id(x: object) -> str:
    """Strip a 'sub-' prefix and return the bare ID string.

    Args:
        x: Subject identifier with or without a 'sub-' prefix.

    Returns:
        The numeric ID as a string.
    """
    return str(x).replace("sub-", "")


ANALYSIS_IDS = {clean_id(s) for s in SUBJECTS}  # Final cohort without the sub- prefix


def load_mmse(path: str, id_col: str, mmse_col: str) -> pd.Series:
    """Read MMSE scores from a raw data file.

    Args:
        path: File name in the raw data folder (.csv or .xlsx).
        id_col: Subject ID column.
        mmse_col: MMSE column.

    Returns:
        MMSE scores indexed by cleaned subject ID.
    """
    f = RAW_DIR / path
    df = pd.read_excel(f) if f.suffix == ".xlsx" else pd.read_csv(f, low_memory=False)
    s = pd.Series(pd.to_numeric(df[mmse_col], errors="coerce").values, index=df[id_col].map(clean_id))
    return s.dropna().groupby(level=0).first()


def load_data() -> pd.DataFrame:
    """Build the per-subject table for the final analysis sample.

    Returns:
        One row per subject with _1/_2 columns for each timepoint.
    """
    sup = pd.read_csv(SUPERAGER_CSV)
    sup["id"] = sup["id"].map(clean_id)
    df = sup[sup["id"].isin(ANALYSIS_IDS)].set_index("id")
    # Rename w1_x/w2_x to x_1/x_2
    df.columns = df.columns.str.replace(r"^w([12])_(.*)$", r"\2_\1", regex=True)

    for tp, files in MMSE_FILES.items():
        mmse = pd.concat([load_mmse(*f) for f in files])
        df[f"mmse_{tp}"] = mmse.groupby(level=0).first().reindex(df.index)
    df["followup_duration"] = df["age_2"] - df["age_1"]
    df["group"] = np.where(df["superager_long"] == 1, "Superager", "Non-superager")
    return df


def split_groups(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Split the sample into the table columns.

    Args:
        df: Per-subject table from load_data.

    Returns:
        Whole cohort, non-superager, and superager data keyed by column name.
    """
    return {
        "Whole cohort": df,
        "Non-superager": df[df["group"] == "Non-superager"],
        "Superager": df[df["group"] == "Superager"],
    }


def format_p_value(p: float) -> str:
    """Format a p-value for the tables.

    Args:
        p: P-value, or NaN for rows without a test.

    Returns:
        An empty string for NaN, "<0.0001" below P_FLOOR, and four decimals otherwise.
    """
    if pd.isna(p):
        return ""
    return "<0.0001" if p < P_FLOOR else f"{p:.4f}"


def fmt(x: pd.Series, style: str) -> str:
    """Format a column summary as mean (SD) or mean (range).

    Args:
        x: Values to summarize.
        style: 'sd' or 'range'.

    Returns:
        Formatted summary.
    """
    x = x.dropna()
    if style == "range":
        lo, hi = (f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}" for v in (x.min(), x.max()))
        return f"{x.mean():.2f} ({lo}–{hi})"
    return f"{x.mean():.2f} ({x.std():.2f})"


def summary_row(groups: Dict[str, pd.DataFrame], label: str, col: str, style: str, test: bool) -> Dict[str, Any]:
    """Summarize one variable for each group with a Welch t-test.

    Args:
        groups: Data for each table column, keyed by column name.
        label: Row label.
        col: Variable to summarize.
        style: 'sd' or 'range'.
        test: Whether to compare superagers and non-superagers.

    Returns:
        Table row.
    """
    p = np.nan
    if test:
        p = stats.ttest_ind(
            groups["Superager"][col].dropna(), groups["Non-superager"][col].dropna(), equal_var=False
        ).pvalue
    row = {"Variable": label, **{g: fmt(d[col], style) for g, d in groups.items()}, "p_value": p}
    row["Whole cohort range"] = fmt(groups["Whole cohort"][col], "range")  # For in-text mean (range)
    return row


def build_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the sample characteristics table.

    Args:
        df: Per-subject table from load_data.

    Returns:
        Table with whole cohort and group columns and p-values.
    """
    groups = split_groups(df)
    sex = df["sex"].str.lower()
    rows = [
        {"Variable": "N", **{g: str(len(d)) for g, d in groups.items()}},
        {
            "Variable": "Female, n (%)",
            **{
                g: f"{(d['sex'].str.lower() == 'female').sum()} ({(d['sex'].str.lower() == 'female').mean() * 100:.1f}%)"
                for g, d in groups.items()
            },
            "p_value": stats.chi2_contingency(pd.crosstab(df["group"], sex))[1],
        },
        summary_row(groups, "Education (years)", "YoE", "sd", True),
    ]

    for tp, section in SECTIONS.items():
        section_rows = [{"Variable": section}, summary_row(groups, "Age", f"age_{tp}", "sd", True)]
        if tp == "2":
            section_rows.append(summary_row(groups, "Follow-up duration (years)", "followup_duration", "sd", True))
        for subsection, variables in TIMEPOINT_SUBSECTIONS.items():
            section_rows.append({"Variable": subsection})
            for label, stem, style, test in variables:
                section_rows.append(summary_row(groups, label, f"{stem}_{tp}", style, test))
        # Section column lets results.Rmd look up cells (e.g., baseline vs follow-up age)
        rows += [{"Section": section, **row} for row in section_rows]

    table = pd.DataFrame(rows)[["Section", "Variable", *groups, "Whole cohort range", "p_value"]]
    table["p_value"] = table["p_value"].map(format_p_value)
    return table.fillna("")


def main() -> None:
    """Build, print, and save the sample characteristics table."""
    table = build_table(load_data())
    print(table.to_string(index=False))
    table.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
