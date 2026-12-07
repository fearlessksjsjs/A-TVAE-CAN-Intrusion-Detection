# A-TVAE: Attention-based Transformer Variational Autoencoder for CAN Bus Intrusion Detection

This repository provides the sanitized dataset and executable source code to reproduce the experimental results and comparative benchmarks in **Section IV** (Table V, Table VI, and Fig. 7) of the manuscript.

## Repository Structure
- `data/cic_iov_2024_sanitized.csv`: De-duplicated CIC-IoV 2024 dataset (3,588 unique CAN payload signatures after removing 99.75% exact row-level duplicates).
- `scripts/sanitize_dataset.py`: Exact row-level de-duplication script used to generate the sanitized dataset from the raw CIC-IoV 2024 decimal CSV files.
- `scripts/run_section4_experiments.py`: End-to-end leakage-free pipeline (Stratified Split -> Train-only Mutual Information Feature Selection -> Standardization -> VAE Enrichment -> 7 Resampling Techniques & Complexity-Matched Baselines) reproducing Table V and Table VI.
- `requirements.txt`: Python package dependencies.

## Setup
```bash
pip install -r requirements.txt