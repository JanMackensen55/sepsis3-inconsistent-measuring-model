# Sepsis-3 is an Inconsistent Measurement Model Limiting Its Use for AI Prediction on Real-World Data

This repository provides access to Experiments 1 and 2 from the paper **"Sepsis-3 is an inconsistent measurement model limiting its use for AI prediction on real-world data"**.

The experiments demonstrate that the various implementation variants of the Sepsis-3 definition found in the literature result in significant differences in the resulting annotations. Furthermore, we show that the comparability of these annotations with expert-annotated data is very limited.

## Table of Contents
- [Installation](#installation)
- [Data Preprocessing](#data-preprocessing)
  - [SepsisExp Data](#sepsisexp-data)
  - [MIMIC-III Data](#mimic-iii-data)
  - [eICU Data](#eicu-data)
- [Experiment 1: Inter-Definition Comparison](#experiment-1-inter-definition-comparison)
- [Experiment 2: Sepsis-3 Compared to Ground Truth](#experiment-2-sepsis-3-compared-to-ground-truth)
- [Citation](#citation)

## Installation

To set up the environment, both a `requirements.txt` file and an `environment.yml` file (for Conda) are provided.

We recommend using **Conda**, since in addition to the Python environment, an **R environment** is also required for the use of the LMEMs (Linear Mixed-Effects Models).

```bash
# Using Conda (recommended)
conda env create -f environment.yml
conda activate <env-name>
```

```bash
# Alternatively, using pip
pip install -r requirements.txt
```

## Data Preprocessing

### SepsisExp Data

We are currently working on the public release of the SepsisExp dataset. Details will be added here once it becomes available.

### MIMIC-III Data

To use the MIMIC-III data, it must first be downloaded from the PhysioNet website:
👉 https://physionet.org/content/mimiciii/1.4/

Afterwards, run the following two preprocessing scripts located in `data/mimic_data/`, in order:

```bash
# Step 1
python mimic3_01_preprocess_icu.py --datapath "path/to/data"

# Step 2
python preprocess2_with_notes_and_icd.py --datapath "path/to/data"
```

### eICU Data

The raw eICU dataset must also be downloaded first:
👉 https://eicu.mit.edu/

Afterwards, run the following script to preprocess the data:

```bash
python eicu_preprocessing.py --datapath "path/to/data"
```

## Experiment 1: Inter-Definition Comparison

Experiment 1 compares the different Sepsis-3 implementation variants against one another. For each comparison, one variant is treated as the gold standard, and the performance of all other variants is measured relative to it.

Based on these results, an LMEM is computed for each variant to determine which implementation component contributes the most variance. Results are saved to a CSV file.

To run the experiment, execute the following script from the `experiments/` directory:

```bash
python experiment_inter_definition_compersion.py --dataset umm --n_cpu 1 --eval_type crosstab
```

**Arguments:**
| Argument | Description |
|---|---|
| `--dataset` | Selects the dataset the experiment runs on (`umm` / `eicu` / `mimic`) |
| `--n_cpu` | Number of CPUs used for multiprocessing. We recommend using multiple CPUs. |
| `--eval_type` | Selects the comparison metric: contingency-table-based metrics (`crosstab`) or cosine similarity (`cosine`) |

The results can then be visualized using the following notebook:
`experiments/analysis/sepsis3_inter_dif_eval.ipynb`

## Experiment 2: Sepsis-3 Compared to Ground Truth

Experiment 2 compares the annotations produced by the different Sepsis-3 implementation variants against ground-truth labels — expert labels in the case of the SepsisExp dataset, and ICD-code-based labels in the case of the eICU dataset.

To run the experiment, first execute:

```bash
python3 experiment_ground_truth.py --dataset umm --n_cpu 1
```

**Arguments:**
| Argument | Description |
|---|---|
| `--dataset` | Selects the dataset the experiment runs on (`umm` / `eicu`) |
| `--n_cpu` | Number of CPUs used for multiprocessing. We recommend using multiple CPUs. |

The results can then be visualized using the following notebooks:
- `experiments/analysis/case_study_defintions.ipynb`
- `experiments/analysis/sepsis3_vs_gold_eval.ipynb`

## Citation

The paper has not yet been published. Citation information will be added here once it becomes available.
