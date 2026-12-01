"""Compute functional connectivity matrices for each subject from the pre-extracted ROI timeseries."""

import logging
import os
import sys
from pathlib import Path
from typing import List, Union

import nibabel as nib
import numpy as np
import pandas as pd
from compute_functional_connectivity import compute_functional_connectivity, visualize_fc_data

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    ALL_TO_ALL_DIR,
    ALL_TO_ALL_LABEL,
    ANNOT_DIR,
    ATLAS,
    COHORTS,
    DEBUG,
    FC_ROOT,
    LABELS_CSV,
    MATRIX_CSV,
    N_PARCELS,
    SCHAEFER_ANNOT,
    SESSIONS,
    SUBCORTICAL_ASEG_CODES,
    SUBJECTS,
    TIMESERIES_FILE,
    TIMESERIES_ROOT,
    cohort_from_id,
)
from log_utils import setup_logging
from pipeline_utils import record_summary

VISUALIZE = False  # Set to True to save a Fisher z connectivity plot for each subject

logger = logging.getLogger(__name__)


def write_combined_labels(labels_csv_path: Path) -> None:
    """Build the ROI labels in mask order from the Schaefer annot files, check them, and save them to CSV.

    Mask order is LH cortical, RH cortical, left subcortical, right subcortical.

    Args:
        labels_csv_path: Path to save the labels CSV.

    Raises:
        ValueError: If the labels do not match the expected atlas layout.
    """
    labels = []
    for hemi in ["lh", "rh"]:
        _, _, names = nib.freesurfer.read_annot(str(ANNOT_DIR / SCHAEFER_ANNOT.format(hemi=hemi)))
        # Skip index 0 which is the medial wall
        labels += [name.decode("utf-8") for name in names[1:]]

    for side in ["Left", "Right"]:
        for structure in SUBCORTICAL_ASEG_CODES:
            labels.append(f"Subcortical {len(labels) + 1}: {side} {structure}")

    # Check the labels line up with the mask values (cortical 1 to N_PARCELS, subcortical N_PARCELS + 1 to N_PARCELS + 14)
    half = N_PARCELS // 2
    if len(labels) != N_PARCELS + 14:
        raise ValueError(f"Expected {N_PARCELS + 14} labels for {ATLAS}, got {len(labels)}")
    if not all(label.startswith("7Networks_LH_") for label in labels[:half]):
        raise ValueError(f"First {half} labels are not all left hemisphere cortical labels")
    if not all(label.startswith("7Networks_RH_") for label in labels[half:N_PARCELS]):
        raise ValueError(f"Labels {half + 1} to {N_PARCELS} are not all right hemisphere cortical labels")
    if (
        labels[N_PARCELS] != f"Subcortical {N_PARCELS + 1}: Left Hippocampus"
        or labels[-1] != f"Subcortical {N_PARCELS + 14}: Right Thalamus"
    ):
        raise ValueError("Subcortical labels are not numbered as expected")

    labels_csv_path.parent.mkdir(parents=True, exist_ok=True)
    labels_csv_path.write_text("\n".join(labels) + "\n")
    print(f"Saved {len(labels)} labels to {labels_csv_path}")


def process_subject_functional(
    subject_id: str,
    ses: str,
    *,
    root_directory: Path,
    output_dir: Path,
    combined_labels: List[str],
) -> bool:
    """Processes a single subject.

    Loads pre-extracted timeseries, computes connectivity, saves the connectivity matrix,
    and optionally, visualizes the matrix. Errors are logged rather than raised.
    One failed subject does not stop the run.

    Args:
        subject_id: Subject ID.
        ses: Timepoint.
        root_directory: Root directory for the timeseries data at a specific timepoint.
        output_dir: Path to the directory where output data is saved.
        combined_labels: List of ROI labels.

    Returns:
        True if the connectivity was computed and saved, False otherwise.
    """
    timeseries_file = root_directory / TIMESERIES_FILE.format(subject=subject_id, ses=ses)

    # Load extracted timeseries
    print(f"--- Processing subject: {subject_id} ---")
    print("Reading extracted timeseries...")
    try:
        timeseries = np.loadtxt(timeseries_file, delimiter=",")
        print("Timeseries loaded")
    except FileNotFoundError:
        logger.warning(f"{subject_id} {ses}: timeseries file not found: {timeseries_file}")
        return False
    except Exception as e:
        logger.exception(f"{subject_id} {ses}: loading timeseries failed: {e!s}")
        return False

    if timeseries is None or timeseries.size == 0:
        logger.error(f"{subject_id} {ses}: no valid timeseries loaded")
        return False

    # Check there is one timeseries column per label to keep connectivity values from being mislabelled
    if timeseries.shape[1] != len(combined_labels):
        logger.error(
            f"{subject_id} {ses}: skipping because the timeseries has {timeseries.shape[1]} ROIs "
            f"but there are {len(combined_labels)} labels"
        )
        return False

    # Compute functional connectivity with the combined atlas
    try:
        _, fisher_z_matrix = compute_functional_connectivity(
            subject_id=subject_id,
            timeseries=timeseries,
            output_dir=output_dir,
            combined_labels=combined_labels,
            ses=ses,
        )
    except Exception as e:
        logger.exception(f"{subject_id} {ses}: computing connectivity failed: {e!s}")
        return False

    # Visualize data if VISUALIZE is set to True at the top of the script
    if VISUALIZE:
        visualize_fc_data(subject_id, fisher_z_matrix, output_dir, ses, True)

    print(f"Processing completed for subject: {subject_id}")
    return True


def get_subjects_to_process(root_directory: Path, output_directory: Path, ses: str, cohort: str) -> List[str]:
    """Generate a list of subjects to process.

    Subjects are included if they are in the final cohort, belong to the given cohort, and have timeseries data
    but no connectivity data generated yet.

    Args:
        root_directory: Path to the root directory containing the timeseries data.
        output_directory: Path to the output directory where connectivity data is saved.
        ses: Session label (e.g., 'ses-01').
        cohort: Cohort to keep (e.g., 'bbhi').

    Returns:
        List of subject IDs to process.
    """
    subjects_to_process = []

    if not root_directory.exists():
        logger.warning(f"{ses}: timeseries directory not found: {root_directory}")
        return subjects_to_process

    csv_path = output_directory / ses / ALL_TO_ALL_DIR / MATRIX_CSV.format(label=ALL_TO_ALL_LABEL)

    if csv_path.exists():
        # Read only the id column because the connectivity values are not needed
        processed_subjects = set(pd.read_csv(csv_path, usecols=["id"])["id"])
    else:
        print("CSV file not found. No subjects have been processed.")
        processed_subjects = set()

    for filename in os.listdir(root_directory):
        subject_id = filename.split("_")[0]
        is_timeseries = filename.startswith("sub-") and filename == TIMESERIES_FILE.format(subject=subject_id, ses=ses)
        if (
            is_timeseries
            and subject_id in SUBJECTS
            and cohort_from_id(subject_id) == cohort
            and subject_id not in processed_subjects
        ):
            subjects_to_process.append(subject_id)

    return subjects_to_process


def main(
    output_dir: Union[str, Path], root_directory: Union[str, Path], ses: str, cohort: str, subjects: List[str]
) -> None:
    """Reads the pre-extracted timeseries data for each subject and computes the functional connectivity matrices.

    Args:
        output_dir: Path where processed data will be output.
        root_directory: Root directory for the timeseries data at a specific timepoint.
        ses: Timepoint.
        cohort: Cohort name for the run summary (e.g., 'bbhi').
        subjects: Subject IDs to process.
    """
    output_dir = Path(output_dir)
    root_directory = Path(root_directory)

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Read combined labels once, generating them from the annot files if they do not exist yet
    if not LABELS_CSV.exists():
        write_combined_labels(LABELS_CSV)
    combined_labels = pd.read_csv(LABELS_CSV, header=None).squeeze().tolist()

    failed = []
    for subject_id in subjects:
        ok = process_subject_functional(
            subject_id,
            ses,
            root_directory=root_directory,
            output_dir=output_dir,
            combined_labels=combined_labels,
        )
        if not ok:
            failed.append(subject_id)

    if subjects:
        record_summary(__file__, cohort, ses, len(subjects) - len(failed), failed)


if __name__ == "__main__":
    setup_logging(debug=DEBUG)

    for ses in SESSIONS:
        for cohort in COHORTS:
            print("-----------------------")
            print(f"Processing {cohort} {ses}")
            print("-----------------------")

            root_directory = TIMESERIES_ROOT / ses

            # Generate a list of subjects to process
            subjects = get_subjects_to_process(root_directory, FC_ROOT, ses, cohort)
            print(f"Number of subjects to process: {len(subjects)}")

            main(
                output_dir=FC_ROOT,
                root_directory=root_directory,
                ses=ses,
                cohort=cohort,
                subjects=subjects,
            )
