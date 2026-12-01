"""Generate SIFT2-weighted structural connectivity matrices with MRtrix tck2connectome.

Builds an ROI-to-ROI connectome for each subject and session from the tractogram and
native space atlas mask. Appends the all-to-all, within-network, and subcortical
matrices to group CSV files.
"""

import logging
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ATLAS: Literal["schaefer200", "schaefer400"] = "schaefer200"
TEST_SUBJECT: Optional[str] = None  # Run only this subject (e.g., "sub-1014")
DEBUG: bool = False  # Show debug messages
N_THREADS = 2  # MRtrix uses all cores otherwise

# Pass ATLAS and TEST_SUBJECT to config.py. Config must be imported after this
os.environ["ATLAS"] = ATLAS
os.environ["TEST_SUBJECT"] = TEST_SUBJECT or ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    ALL_TO_ALL_DIR,
    ALL_TO_ALL_LABEL,
    COHORTS,
    DWI_MASK,
    LABELS_CSV,
    MASK_ROOT,
    MATRIX_CSV,
    MRTRIX_BIN,
    SC_ROOT,
    SESSIONS,
    SIFT2_WEIGHTS,
    SUBJECTS,
    TRACTOGRAM,
    TRACTOGRAM_DIRS,
)
from log_utils import run_log_path, setup_logging  # noqa: E402
from pipeline_utils import summary_entry, summary_text  # noqa: E402

# Import functions from functional connectivity script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fmri_analysis"))
from compute_functional_connectivity import (  # noqa: E402
    create_network_mappings,
    prepare_directories,
)

logger = logging.getLogger(__name__)


def get_subjects_to_process(tractogram_dir: Path, mask_dir: Path, output_dir: Path, ses: str) -> List[str]:
    """Generate a list of subjects to process.

    Subjects are chosen based on whether they have a native space mask and the tractogram file
    but don't already have an entry in the output CSV.

    Args:
        tractogram_dir: Path to the directory containing the tractogram files.
        mask_dir: Path to the directory containing the native space masks.
        output_dir: Path to the output directory where matrices will be saved.
        ses: Timepoint (format ses-01 or ses-02).

    Returns:
        List of subject IDs to process.
    """
    subjects_to_process = []
    tractogram_subjects = []

    # Find the subs with tractograms
    for sub_dir in tractogram_dir.glob("sub-*"):
        if not sub_dir.is_dir() or "_ses-" not in sub_dir.name:
            continue
        sub, session = sub_dir.name.split("_", 1)  # For example, sub-1283 and ses-02

        # Skip other sessions and subjects outside the final cohort before checking their files
        if session != ses or sub not in SUBJECTS:
            continue

        full = sub_dir / TRACTOGRAM.format(subject=sub, ses=session)
        weights_full = sub_dir / SIFT2_WEIGHTS.format(subject=sub, ses=session)

        if full.is_file() and weights_full.is_file():
            tractogram_subjects.append(sub_dir.name)
        elif not full.is_file():
            logger.warning(f"{sub} {ses}: tractogram not found: {full}")
        else:
            logger.warning(f"{sub} {ses}: SIFT2 weights not found: {weights_full}")

    # Define output CSV paths
    all_to_all_csv = output_dir / ses / ALL_TO_ALL_DIR / MATRIX_CSV.format(label=ALL_TO_ALL_LABEL)

    # Load existing subjects from CSV if it exists
    existing_subjects = set()
    if all_to_all_csv.exists():
        print("Output CSV exists. Checking for already processed subjects...")
        try:
            existing_df = pd.read_csv(all_to_all_csv, index_col="Unnamed: 0")
            existing_subjects = set(existing_df.index)
        except Exception as e:
            logger.exception(f"{ses}: error reading existing CSV {all_to_all_csv}: {e}")

    # Iterate through subjects with tractograms
    for subject in tractogram_subjects:
        sub, session = subject.split("_")

        # Check if native space mask exists
        mask_file = mask_dir / session / sub / DWI_MASK.format(subject=sub, ses=session)
        # Check if subject is already processed (in the CSV)
        if mask_file.exists() and sub not in existing_subjects and session == ses:
            subjects_to_process.append(sub)
        elif not mask_file.exists() and session == ses:
            logger.warning(f"{sub} {ses}: native space mask not found: {mask_file}")

    print(f"Number of subjects to process: {len(subjects_to_process)}")
    return subjects_to_process


def save_structural_connectivity(
    subject_id: str, label: str, matrix: np.ndarray, roi_names: List[str], output_dir: Path
) -> None:
    """Save structural connectivity matrix without normalization.

    Only saves to the group CSV file, not individual subject files. Checks for a partial
    run and replaces the subject's row if needed.

    Args:
        subject_id: Subject ID.
        label: Label for the matrix (e.g., 'all_to_all_roi').
        matrix: Connectivity matrix.
        roi_names: List of ROI names.
        output_dir: Directory to save the output file.
    """
    # Ensure the output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Prepare the group file path
    all_subjects_file = output_dir / MATRIX_CSV.format(label=label)

    # Flatten the matrix and skip diagonal elements
    flat_data = []
    column_names = []

    for i in range(len(roi_names)):
        for j in range(i + 1, len(roi_names)):  # Start from i+1 to get upper triangle only
            if i != j:  # Skip diagonal
                flat_data.append(matrix[i, j])
                column_names.append(f"{roi_names[i]}-{roi_names[j]}")

    # Create new row for this subject
    subject_df = pd.DataFrame([flat_data], index=[subject_id], columns=column_names)

    if all_subjects_file.exists():
        # Read existing file and check for a partial run
        all_subjects_df = pd.read_csv(all_subjects_file, index_col=0)
        all_subjects_df = all_subjects_df.drop(index=subject_id, errors="ignore")

        # Append new subject
        updated_df = pd.concat([all_subjects_df, subject_df])
        updated_df.to_csv(all_subjects_file)
    else:
        # Create new file with this subject
        subject_df.to_csv(all_subjects_file)


def visualize_sc_data(
    subject_id: str, connectivity_matrix: np.ndarray, output_directory: Path, ses: str, cmap: str = "RdBu_r"
) -> None:
    """Visualize structural connectivity matrices using the same colormap as functional connectivity.

    Args:
        subject_id: Subject ID for labeling the figure.
        connectivity_matrix: The structural connectivity matrix.
        output_directory: Directory to save the visualization.
        ses: Session identifier (e.g., "ses-01" or "ses-02").
        cmap: Colormap to use (default 'RdBu_r' to match FC visualization).
    """
    # Set up the figure
    plt.figure(figsize=(10, 8))

    # For structural connectivity, scale colors from 0 to the max value
    vmax = np.max(connectivity_matrix)

    # Create the heatmap
    im = plt.imshow(connectivity_matrix, cmap=cmap, vmin=0, vmax=vmax)

    # Add a colorbar
    cbar = plt.colorbar(im)
    cbar.set_label("Normalized Number of Streamlines")

    # Set title and labels
    plt.title(f"Structural Connectivity: {subject_id} ({ses})")
    plt.xlabel("ROI Index")
    plt.ylabel("ROI Index")

    # Ensure output directory exists
    vis_dir = Path(output_directory) / ses / "visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Save the figure
    output_file = vis_dir / f"{subject_id}_{ses}_structural_connectivity.png"
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved visualization to {output_file}")


def generate_structural_connectivity(
    *,
    subject: str,
    tractogram_dir: Path,
    mask_dir: Path,
    output_dir: Path,
    ses: str,
    labels_csv_path: Path,
    run_visualization: bool = True,
) -> Optional[np.ndarray]:
    """Generate a structural connectivity matrix using MRtrix tck2connectome focusing on ROI-to-ROI connectivity.

    Args:
        subject: Subject ID.
        tractogram_dir: Directory containing tractogram files.
        mask_dir: Directory containing native space masks.
        output_dir: Directory to save output files.
        ses: Session / timepoint (format ses-01 or ses-02).
        labels_csv_path: Path to the CSV file containing ROI labels.
        run_visualization: Whether to visualize the matrix after generation.

    Returns:
        The generated connectivity matrix, or None if tck2connectome failed or flagged poor registration.
    """
    tractogram_file = tractogram_dir / f"{subject}_{ses}" / TRACTOGRAM.format(subject=subject, ses=ses)
    weights_file = tractogram_dir / f"{subject}_{ses}" / SIFT2_WEIGHTS.format(subject=subject, ses=ses)

    print(f"Tractogram file: {tractogram_file}")
    print(f"Weights file: {weights_file}")

    mask_file = mask_dir / ses / subject / DWI_MASK.format(subject=subject, ses=ses)

    # Create output directories
    prepare_directories(
        output_dir, ses, [ALL_TO_ALL_DIR, "within_network_matrices", "subcortical_matrices", "visualization"]
    )

    # Create a temporary file for the matrix
    temp_dir = tempfile.gettempdir()
    temp_matrix_file = Path(temp_dir) / f"{subject}_{ses}_temp_matrix.csv"

    # Create a temporary file for the output
    temp_output_file = Path(temp_dir) / f"{subject}_{ses}_temp_output.txt"

    # Create the out_assignments file path
    # This allows future use of connectome2tck
    out_assignments_file = Path(output_dir) / f"out_assignments/{subject}_{ses}_out_assignments.txt"
    out_assignments_file.parent.mkdir(parents=True, exist_ok=True)

    # Run tck2connectome to generate the connectivity matrix
    cmd = [
        "tck2connectome",
        str(tractogram_file),
        str(mask_file),
        str(temp_matrix_file),
        "-out_assignments", str(out_assignments_file),  # Save assignments
        "-tck_weights_in", str(weights_file),  # File for SIFT2 weights
        "-force",  # Overwrite existing files
        "-zero_diagonal",  # Set diagonal elements to zero
        "-symmetric",  # Ensure matrix is symmetric
        "-scale_invnodevol",  # Scale by the inverse size of each node that the streamlines connect to
        "-nthreads", str(N_THREADS),
    ]  # fmt: skip

    try:
        print(f"Processing {subject} for {ses}...")

        # Run command and capture both stdout and stderr
        with open(temp_output_file, "w") as output_file:
            subprocess.run(cmd, stdout=output_file, stderr=subprocess.STDOUT, text=True, check=True)

        # Check for the warning message about poor registration
        with open(temp_output_file) as output_file:
            output = output_file.read()

        if "tck2connectome: [WARNING] (This may indicate a poor registration)" in output:
            logger.warning(f"{subject} {ses}: poor registration detected. Skipping this subject.")
            return None

        # If no poor registration warning, proceed normally
        print(f"Successfully created connectivity matrix for {subject}")

        # Read the generated connectivity matrix
        connectivity_matrix = np.loadtxt(temp_matrix_file, delimiter=",")

        # Read labels from CSV (same as in functional connectivity)
        combined_labels = pd.read_csv(labels_csv_path, header=None).squeeze().tolist()

        # Process network-specific matrices
        process_network_matrices(subject, connectivity_matrix, combined_labels, output_dir, ses)

        # Save the connectivity data to CSV
        # Saved last since get_subjects_to_process uses this CSV to mark subjects as done
        all_to_all_dir = output_dir / ses / ALL_TO_ALL_DIR
        save_structural_connectivity(
            subject_id=subject,
            label=ALL_TO_ALL_LABEL,
            matrix=connectivity_matrix,
            roi_names=combined_labels,
            output_dir=all_to_all_dir,
        )

        # To run visualization
        if run_visualization:
            visualize_sc_data(
                subject_id=subject, connectivity_matrix=connectivity_matrix, output_directory=output_dir, ses=ses
            )

        return connectivity_matrix

    except subprocess.CalledProcessError as e:
        # temp_output_file holds tck2connectome's own error message
        logger.error(f"{subject} {ses}: tck2connectome failed: {e}\n{temp_output_file.read_text()}")
        return None

    finally:
        # Clean up temporary files
        temp_matrix_file.unlink(missing_ok=True)
        temp_output_file.unlink(missing_ok=True)


def process_network_matrices(
    subject_id: str, full_matrix: np.ndarray, combined_labels: List[str], output_dir: Path, ses: str
) -> None:
    """Process and save network-specific connectivity matrices.

    Args:
        subject_id: Subject ID.
        full_matrix: Full connectivity matrix.
        combined_labels: List of region labels.
        output_dir: Output directory.
        ses: Session / timepoint.
    """
    # Create network mappings
    network_mappings = create_network_mappings(combined_labels)

    # Process each network
    for network, indices in network_mappings.items():
        # Skip subcortical ROIs to handle separately
        if network == "Subcortical":
            continue

        # Extract network submatrix
        network_matrix = full_matrix[np.ix_(indices, indices)]
        network_labels = [combined_labels[i] for i in indices]

        # Save network connectivity data
        network_dir = output_dir / ses / "within_network_matrices"
        save_structural_connectivity(
            subject_id=subject_id,
            label=f"{network}_within_network",
            matrix=network_matrix,
            roi_names=network_labels,
            output_dir=network_dir,
        )

    # Process subcortical matrices if available
    if "Subcortical" in network_mappings:
        subcortical_indices = network_mappings["Subcortical"]

        # All subcortical ROIs
        subcortical_matrix = full_matrix[np.ix_(subcortical_indices, subcortical_indices)]
        subcortical_labels = [combined_labels[i] for i in subcortical_indices]

        # Save all subcortical connectivity data
        subcortical_dir = output_dir / ses / "subcortical_matrices"
        save_structural_connectivity(
            subject_id=subject_id,
            label="all_subcortical_rois",
            matrix=subcortical_matrix,
            roi_names=subcortical_labels,
            output_dir=subcortical_dir,
        )

        # Process bilateral subcortical structures
        subcortical_structures = {}

        # Group subcortical regions by structure
        for idx in subcortical_indices:
            label = combined_labels[idx]
            if isinstance(label, bytes):
                label = label.decode("utf-8")

            # Extract structure name without "Left" or "Right" prefix
            if ":" in label:
                structure_name = label.split(":")[1].strip()
                if "Left" in structure_name:
                    structure_name = structure_name.replace("Left", "").strip()
                elif "Right" in structure_name:
                    structure_name = structure_name.replace("Right", "").strip()

                if structure_name not in subcortical_structures:
                    subcortical_structures[structure_name] = []
                subcortical_structures[structure_name].append(idx)

        # Process each bilateral structure
        for structure_name, indices in subcortical_structures.items():
            if len(indices) > 0:
                structure_matrix = full_matrix[np.ix_(indices, indices)]
                structure_labels = [combined_labels[i] for i in indices]

                # Save structure connectivity data
                save_structural_connectivity(
                    subject_id=subject_id,
                    label=f"{structure_name.strip()}_bilateral",
                    matrix=structure_matrix,
                    roi_names=structure_labels,
                    output_dir=subcortical_dir,
                )


def main() -> None:
    """Main function to process structural connectivity for subjects."""
    # Create output directory if it does not exist
    SC_ROOT.mkdir(parents=True, exist_ok=True)

    # Set up logging
    log_path = run_log_path(__file__, "structural_connectivity", ATLAS, TEST_SUBJECT)
    setup_logging(log_path, debug=DEBUG)
    print(f"Log: {log_path}")

    # Set up MRtrix
    os.environ["PATH"] = f"{MRTRIX_BIN}:{os.environ['PATH']}"

    summary = []
    for cohort in COHORTS:
        for ses in SESSIONS:
            print("------------------------------")
            print(f"Processing {cohort} {ses}...")
            print("------------------------------")

            tractogram_dir = TRACTOGRAM_DIRS[cohort]

            # Create output directories if they do not exist
            prepare_directories(
                SC_ROOT,
                ses,
                [ALL_TO_ALL_DIR, "within_network_matrices", "subcortical_matrices", "visualization"],
            )

            # Get subjects to process
            subjects = get_subjects_to_process(tractogram_dir, MASK_ROOT, SC_ROOT, ses)

            # For testing with a single subject
            # subjects = ["sub-1191"]

            # Track both failed and successful subjects
            successful_subjects = []
            failed_subjects = []

            # Process each subject
            for subject in subjects:
                logger.info(f"Processing {subject} for {ses}...")

                try:
                    result = generate_structural_connectivity(
                        subject=subject,
                        tractogram_dir=tractogram_dir,
                        mask_dir=MASK_ROOT,
                        output_dir=SC_ROOT,
                        ses=ses,
                        labels_csv_path=LABELS_CSV,
                        run_visualization=False,
                    )

                    # Check if processing was successful
                    if result is not None:
                        successful_subjects.append(subject)
                        logger.info(f"Successfully processed {subject}")
                    else:
                        failed_subjects.append(subject)
                        logger.error(
                            f"{subject} {ses}: failed to process. generate_structural_connectivity returned None"
                        )

                except Exception as e:
                    logger.exception(f"{subject} {ses}: error during processing: {e!s}")
                    failed_subjects.append(subject)

            if subjects:
                summary.append(summary_entry(__file__, cohort, ses, len(successful_subjects), failed_subjects))

    # Log the same summary the pipelines print
    logger.info(summary_text(summary, ATLAS))


if __name__ == "__main__":
    main()
