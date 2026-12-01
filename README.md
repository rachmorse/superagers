## Superagers Research Study

This repository contains the analysis scripts from our study on superagers which explores their structural connectivity, functional connectivity, and structure-function coupling. 

## Usage
This repository provides details on the analyses for transparency. The dataset is not included, though it can be requested with appropriate ethical approval.

## Installation
Install the dependencies with `poetry install` then activate the environment with `poetry shell`.

This repository uses R 4.5.0, Python 3.12, FSL 6.0.4, SPM12, FreeSurfer 6.0, and MRtrix 3.0.8.

## Configuration
`config.py` defines the data paths and other settings shared across the pipeline. 

`pipeline_utils.py` holds helpers shared by the pipeline scripts.

`log_utils.py` holds the shared logging setup. Run logs are saved in `logs/`.

Set the atlas (`ATLAS`, Schaefer 200 or 400), an optional single subject (`TEST_SUBJECT`), and debug messages (`DEBUG`) at the top of each `run_*_pipeline.py` script or at the top of standalone scripts such as `generate_structural_matrices.py`.

## License
The code is available under the MIT License allowing others to reuse and adapt it with appropriate credit.

## Table of Contents

- [Folders](#folders)
  - [superager_classification](#superager_classification)
  - [fsaverage_masks](#fsaverage_masks)
  - [fmri_analysis](#fmri_analysis)
  - [structural_analysis](#structural_analysis)
  - [structure_function_coupling](#structure_function_coupling)
  - [en_svm_models](#en_svm_models)
  - [analyses](#analyses)

## Folders

### superager_classification
- **Purpose:** Clean data from our cohort to merge the relevant files and classify participants as superagers or typical older adults. 
- **Scripts:**
    - `check_invalid_nps.R`: Saves comments about participants' neuropsychological data to read manually and remove invalid data. 
    - `cleaning_bbhi_data.ipynb`: Cleans Barcelona Brain Health Initiative (BBHI) data for merge.
    - `cleaning_bbhi_senior_data.ipynb`: Cleans BBHI senior data for merge.
    - `superager_classification.ipynb`: Classifies participants as superagers or typical older adults. 

### fsaverage_masks
- **Purpose:** Transform the fsaverage Schaefer 200 or Schaefer 400 atlas and recon-all aseg parcellation to combined atlases in native diffusion-weighted imaging (DWI) and native-T1 blood-oxygen-level-dependent (BOLD) space.
- **Scripts:**
    - `01_fsaverage_to_t1.py`: Transforms Schaefer atlas from fsaverage to each subject's T1 space. 
    - `02_subcortical_to_t1.py`: Extracts subcortical regions from aseg.mgz files.
    - `03_combine_t1_atlases.py`: Stacks Schaefer cortical and subcortical masks into a single subject-specific atlas in T1 space.
    - `04_t1_to_dwi_bold.py`: Transforms the Schaefer/subcortical atlases from T1 space into native DWI and native-T1 BOLD space. 
    - `run_masks_pipeline.py`: Runs all scripts above looping through each timepoint and cohort.  

### fmri_analysis
- **Purpose:** Extract timeseries data and compute functional connectivity correlations. 
- **Scripts:**
    - `01_extract_subjects_timeseries.py`: Extracts timeseries data from BOLD images using Schaefer/subcortical atlases. 
        - Uses functions in `extract_timeseries.py`.
    - `02_compute_subject_functional_connectivity.py`: Computes functional connectivity matrices from the timeseries and applies the Fisher z-transformation.
        - Uses functions in `compute_functional_connectivity.py`.
    - `run_fmri_pipeline.py`: Runs both scripts above looping through each timepoint and cohort.
    - `motion_table.py`: Generates the supplementary table comparing scrubbing and framewise displacement between superagers and typical older adults at each timepoint.
- **Notes:**
    - The scripts used to preprocess fMRI data are available in another [repository](https://github.com/rachmorse/fmri_preprocessing).

### structural_analysis
- **Purpose:** Use Multi-Shell Multi-Tissue Constrained Spherical Deconvolution (MSMT-CSD) to calculate white matter tracts and extract structural connectivity matrices. 
- **Scripts:**
    - `tractography_parallelized.py`: Runs the complete tractography pipeline. Performs rigid-body coregistration (structural to diffusion), tissue response function estimation, Fiber Orientation Distribution (FOD) estimation using MSMT-CSD, and Anatomically-Constrained Tractography (ACT) with SIFT2.
        - Uses `spm_coregister_parcellation.m` for the rigid-body coregistration. 
    - `generate_structural_matrices.py`: Computes structural connectivity matrices. 
        - Uses functions in `compute_functional_connectivity.py`.
- **Notes:**
    - The scripts used in DWI preprocessing are available in another [repository](https://github.com/rachmorse/dwi_preprocessing). 

### structure_function_coupling
- **Purpose:** Prepare and calculate structure-function coupling (SFC) metrics. 
- **Scripts:**
    - `01_convert_to_individual_matrix.py`: Converts functional and structural connectivity data into individual 214x214 (Schaefer 200) or 414x414 (Schaefer 400) matrices. 
    - `02_structural_functional_coupling.py`: Computes SFC. 
    - `plot_group_connectivity_figure.py`: Plots group-averaged structural connectivity, functional connectivity, and SFC for the SFC explanatory figure.
    - `run_sfc_pipeline.py`: Runs the two numbered scripts above looping through each timepoint and cohort.

### en_svm_models
- **Purpose:** Prepare and run logistic elastic net and linear support vector machine (SVM) models to classify participants as superagers or typical older adults.
- **Scripts:**
    - `prep_data_for_ml.py`: Prepares data for the elastic net and SVM models.
    - `run_classifier.py`: Runs elastic net or linear SVM classification predicting superager status using nested cross-validation and permutation testing.
    - `summarize_models.py`: Summarizes the AUC, confidence interval, and permutation p-value of each elastic net and SVM model with FDR-adjusted p-values.
    - `plot_feature_importance.py`: Plots the top 20 features from SFC elastic net models as bar charts. Includes a brain plot panel with cortical and subcortical regions. 
    - `plot_en_svm_importance.py`: Plots SFC feature importance from the elastic net vs SVM models and computes their Spearman correlation and top feature overlap.
    - `make_top_features_table.py`: Generates the supplementary table listing the top 50 features from each SFC elastic net model with their elastic net and SVM ranks.

### analyses

- **Purpose:** Run the mixed-effects analyses and compile all results, tables, and figures into the results section.
- **Scripts:**  
    - `prep_weighted_global_roi_averages.py`: Computes voxel-weighted global, sensory, heteromodal, and memory-relevant network averages for SFC.
    - `analyses.R`: Runs the full results pipeline: mixed-effects models for episodic memory, superager status, and SFC with FDR correction.
    - `results.Rmd`: R Markdown document that sources `analyses.R` and auto-fills the results section with model outputs.
    - `plot_sfc_difference.py`: Computes superager vs. typical older adult SFC difference maps for each atlas and renders cortical/subcortical views.
    - `plot_sfc_em_cortex.py`: Combines the figure from `plot_sfc_difference.py` with forest plots of the mixed-effects results saved by `analyses.R`.
    - `plot_sfc_atlas_maps.py`: Plots the Schaefer 200 and 400 SFC difference maps for the supplement.
    - `demographics_table.py`: Generates the participant characteristics table comparing superagers and typical older adults at each timepoint.
    - `classification_flow_figure.py`: Plots the flow of participants through superager classification at baseline and follow-up.
    - `make_source_data.py`: Generates the source data file for the main figures.
