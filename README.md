# UCL_AD_DNN

Notebooks for a UCL thesis on staging Alzheimer's disease from biomarkers.

An event-based model (EBM) estimates the order in which biomarkers become abnormal, then uses that order to place a person at a disease stage. This project asks whether a small neural network trained only on synthetic data can do the same job, and whether what it learns carries over to real data from ADNI (the Alzheimer's Disease Neuroimaging Initiative).

## How it works

1. Each synthetic biomarker follows a sigmoid along a 0-100 disease timeline, with its own onset, gradient and added noise. A subject's stage is the number of onsets already passed.
2. A multilayer perceptron (MLP) is trained on that data to predict the stage or the position on the timeline. A KDE-based EBM is the benchmark.
3. Sigmoids are fitted to the average ADNI baseline biomarkers in each diagnosis group. Their directions and gradients shape the synthetic training data.
4. The trained MLPs are run on ADNI data and compared with the EBM's stages and with diagnosis.

## Notebooks

| Notebook | What it does |
| --- | --- |
| `00_synth_data_test` | First synthetic data and EBM fitting |
| `01A_synth_data_model` | First MLP, on 500 synthetic biomarkers |
| `01B_pred_stage` | MLP under different data sizes, noise levels and event orders |
| `02_pred_sequence` | Predicts biomarker onset times from stage and biomarkers |
| `03_ADNI_data` | Cleans and merges the ADNI tables, with a first test on real data |
| `04_fitted_simgoid_Synthetic` (and `copy`) | Fits sigmoids to ADNI group averages and trains on data generated from them; `copy` is the later version |
| `05_fitting_ebm_to_data` | Unfinished; only loads the data |
| `06_collate_everything` | The main experiments and results |
| `test` | Early version of the sigmoid fitting |

## Main results

All from `06_collate_everything`. "Within one" means the predicted stage is at most one away from the reference.

- **Synthetic data, 11 biomarkers, one event order:** the MLP is within one stage for over 99% of test subjects in all three set-ups. Exact accuracy differs between the two saved runs: 72-83% for the MLP against 69-89% for the EBM in the first, and about 73% against 63-67% in the later one, which only covers the first set-up (random gradients, evenly spaced onsets).
- **Harder synthetic data:** exact MLP accuracy falls from 73% to 56% when the data mixes 100 event orders, each with its own gradients, and to 40% when the noise scale rises from 0.2 to 0.5.
- **ADNI, 11 biomarkers:** averaged predictions from MLPs given the biomarker directions are within one of the EBM's stage for 44-64% of rows. With random gradients this drops to 9-11%, below the 26% noted for pure guessing.
- **Link to diagnosis:** Spearman correlation is 0.50-0.52 for the direction-informed MLPs, 0.18-0.43 with random gradients and 0.49 for the EBM.
- **ADNI, 125 features:** this did not work well. The MLPs almost never matched the EBM's stage, and their correlation with diagnosis was 0.33-0.35, against 0.54 for the EBM.

## Running it

The notebooks were run with Python 3.12 and CUDA 12.6; the Torch version was not recorded. They use PyTorch, NumPy, SciPy, pandas, Polars, Matplotlib, scikit-learn, tqdm and the `kde_ebm` package. A GPU is used if there is one.

Notebooks `00` to `02` need no ADNI data. For the rest, put the ADNI files under `data/ADNI/` with the names used in `03_ADNI_data`, then run that notebook first: it writes the merged tables to `data/merged_data/`. Some notebooks save to subfolders of `data/` and `models/`, which you may need to create.

## Data

ADNI data is not included and cannot be shared here. To get it, apply to ADNI at https://adni.loni.usc.edu. Notebook outputs that showed individual participants have been removed; summary results remain.
