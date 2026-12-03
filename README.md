# Budget-Constrained Satellite Telemetry Investigation using an LSTM Autoencoder and a Deep Q-Network

Avula Dinesh Kumar (BL.SC.P2DSC25006) and Chamikar Peraboina (BL.SC.P2DSC25009)
Course 24DS742 Reinforcement Learning, M.Tech Data Science, Amrita Vishwa Vidyapeetham, Bengaluru
Guide: Dr. Bharath K. P.

## What the project does

An alarm on a satellite does not say which of the many telemetry channels explain it, and an operator can open only a few. This project treats that as a decision problem on real ESA telemetry.

1. An LSTM autoencoder reads a 128-sample window (3.2 hours) of 12 channels and flags unusual windows. Its reconstruction error for each channel is the evidence.
2. A Deep Q-Network (DQN) uses that evidence to choose which channels to open first, with a budget of 5 channels per event. It gets +1 for a channel that is annotated for the event and -1 otherwise, so the return is 2 x hits - 5.
3. The DQN is compared with Random, Fixed Priority, LSTM-Greedy and an Oracle upper bound, using 5-fold cross-validation, 5 seeds and paired Wilcoxon tests.

## Dataset

ESA Anomaly Detection Benchmark (ESA-ADB), Mission 1: real, anonymised ESA telemetry from 2000 to 2013 with expert-annotated events. Source: https://zenodo.org/records/12528696 and https://github.com/kplabs-pl/ESA-ADB.

The project uses 12 target channels (channel_41, 45, 43, 14, 21, 29, 48, 52, 31, 22, 39, 15) and 168 annotated events. The raw data and the large preprocessed files (`*.parquet`) are not in this repository because of their size. Notebook 01 rebuilds them from the raw data.

## Folder layout

| Path | Contents |
|---|---|
| `notebooks/01_preprocessing.ipynb` | 90 s grid, short-gap filling, event split, label-clean segments |
| `notebooks/02_lstm_autoencoder.ipynb` | LSTM autoencoder training, threshold on validation, test metrics |
| `notebooks/03_dqn_investigation.ipynb` | Window scoring, investigation cases, environment, DQN with 5 seeds, baselines |
| `notebooks/05_extended_experiments.ipynb` | 5-fold cross-validation, ablation, budget sweep, anomaly-score variants |
| `notebooks/06_improved_pipeline.ipynb` | Final pipeline: overlapping-window detection and DQN training augmentation |
| `notebooks/04_final_results.ipynb` | Consolidated tables and plots |
| `src/` | The notebook sources (`0x_*.py`), `rl_utils.py` and `dqn_core.py` |
| `outputs/` | Results of every step: CSV tables, 23 plots, trained models, per-case results |

To re-run, open the notebooks from inside `notebooks/` in the order 01, 02, 03, 05, 06, 04. They expect the selected Mission 1 channel files at `../ESA_Mission1_Selected/`. Requirements: Python 3.10 or newer, numpy, pandas, pyarrow, scikit-learn, scipy, matplotlib, tensorflow 2.16 or newer.

## Main results (final pipeline, 5-fold cross-validation, 138 cases, budget 5)

| Method | Avg. reward | Hits / 5 | Precision@5 | Recall@5 | Unnecessary |
|---|---:|---:|---:|---:|---:|
| **DQN (5 seeds)** | **3.25 ± 0.05** | **4.12** | **0.825 ± 0.005** | **0.775** | **0.88** |
| LSTM-Greedy | 2.74 | 3.87 | 0.774 | 0.702 | 1.13 |
| Fixed Priority | 1.61 | 3.30 | 0.661 | 0.575 | 1.70 |
| Random | 0.25 | 2.62 | 0.525 | 0.417 | 2.38 |
| Oracle (upper bound) | 3.61 | 4.30 | 0.861 | 0.817 | 0.70 |

Paired Wilcoxon tests on per-event hits (n = 138): the DQN beats LSTM-Greedy by 0.25 hits per event (95% CI 0.14 to 0.36, p = 0.0006), Fixed Priority by 0.82 hits (p < 0.0001) and Random by 1.50 hits (p < 0.0001).

Detection coverage: the final pipeline finds a detected window for 138 of 168 events, against 130 with non-overlapping windows. End-to-end Recall@5 over all 168 events rises from 0.588 to 0.637.

Budget sensitivity (Precision at budget):

| Budget | DQN | LSTM-Greedy | Fixed Priority | Random |
|---:|---:|---:|---:|---:|
| 3 | 0.932 | 0.855 | 0.700 | 0.525 |
| 5 | 0.825 | 0.774 | 0.661 | 0.525 |
| 7 | 0.685 | 0.674 | 0.633 | 0.525 |

The DQN is significantly better than Fixed Priority and Random at every budget, and significantly better than LSTM-Greedy at budget 5 only.

LSTM autoencoder at the frozen threshold 0.01862:

| Split | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Validation | 0.799 | 0.495 | 0.611 | 0.636 | 0.810 |
| Test | 0.748 | 0.399 | 0.521 | 0.517 | 0.745 |

## Evaluation fault found and fixed

The first version of the DQN evaluation ignored the case it was asked to load, so some events were scored against the wrong event. Its reported test reward (3.00) did not match its own hits (which imply 1.61). Cases are now loaded by index, and an assertion checks that reward equals 2 x hits - 5 for every episode.

## Limitations

- 30 of 168 events, mostly very short, are never detected, so the DQN cannot investigate them.
- Splits are random, not chronological, and only one mission and 12 channels were used.
- Annotations show that a channel was associated with an event, not that it caused it.
- The DQN's lead over LSTM-Greedy is about a quarter of a channel per event.
- Other detectors and other reinforcement learning methods were not compared.
