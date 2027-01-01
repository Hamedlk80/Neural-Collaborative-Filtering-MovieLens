# Neural Collaborative Filtering on MovieLens

A PyTorch implementation and empirical evaluation of **Neural Collaborative Filtering (NCF)** for implicit-feedback movie recommendation. This repository contains two experiments on **MovieLens Latest Small** and **MovieLens 1M**, including model training, ranking evaluation, trained checkpoints (where sharing is permitted), and a comparison with the original NCF paper.

This project was developed by **Mohammad Ali Lotfi Kooshali** as the practical component of Phase 1 of the *Agentic Recommender Systems* master's research roadmap.

## Overview

The project investigates how neural networks can model user–item interactions beyond conventional matrix factorization.

- Implements Generalized Matrix Factorization (GMF), Multi-Layer Perceptron (MLP), and Neural Matrix Factorization (NeuMF).
- Compares NeuMF trained from scratch with NeuMF initialized from separately pretrained GMF and MLP models.
- Uses implicit feedback, negative sampling, validation-based model selection, and top-K recommendation.
- Evaluates against an item-popularity baseline and the published NCF benchmark.
- Includes executed Jupyter notebooks, experiment logs, evaluation plots, and the Phase 1 research report in Persian.

## Experimental results

### Experiment 1 — MovieLens Latest Small

An initial implementation on the MovieLens development dataset, using a chronological per-user train/validation/test split.

| Dataset statistic | Value |
|---|---:|
| Users | 610 |
| Rated movies | 9,724 |
| Total ratings | 100,836 |
| Training interactions | 99,616 |
| Validation interactions | 610 |
| Test interactions | 610 |

The NeuMF model uses 16-dimensional GMF embeddings, 32-dimensional MLP embeddings, four sampled negatives per positive training interaction, and binary cross-entropy with logits. The MLP input has dimension 64, followed by dense layers with dimensions 32, 16, and 8. Training uses Adam (learning rate 0.001, batch size 2,048, 10 epochs, seed 42). The best checkpoint was selected at epoch 9 based on validation NDCG@10.

Each evaluation example contains one held-out positive and 100 sampled negatives.

| Model | HR@10 | NDCG@10 | Precision@10 | Recall@10 | MRR | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| Item Popularity | 0.6000 | 0.3575 | 0.0600 | 0.6000 | 0.2991 | — |
| **NeuMF** | **0.6918** | **0.4325** | **0.0692** | **0.6918** | **0.3652** | **0.3522** |

NeuMF achieved an HR@10 of **69.18%**, improving on the popularity baseline by **9.18 percentage points**. The corresponding improvement in NDCG@10 was **7.50 percentage points**.

MovieLens Latest Small is used here as a development experiment, not as a direct replication of the original paper's benchmark.

### Experiment 2 — MovieLens 1M

The second experiment uses the MovieLens 1M interaction files and test candidates distributed through the [original NCF authors' repository](https://github.com/hexiangnan/neural_collaborative_filtering/tree/master/Data). This makes comparison with the MovieLens results in Table 2 of the original paper more meaningful.

| Dataset statistic | Value |
|---|---:|
| Users | 6,040 |
| Items in the NCF interaction files | 3,706 |
| Total observed interactions | 1,000,209 |
| Official training interactions | 994,169 |
| Development training interactions | 988,129 |
| Validation interactions | 6,040 |
| Official test interactions | 6,040 |
| User–item matrix sparsity | 95.53% |

#### Configuration

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Predictive factors | 64 |
| Batch size | 1,024 |
| Training negative samples | 4 per positive |
| Adam learning rate | 0.001 |
| SGD learning rate | 0.005 |
| Pretraining fusion weight (alpha) | 0.5 |
| Maximum epochs per stage | 20 |
| Early-stopping patience | 5 |
| Random seed | 42 |
| Final refit on official training set | Yes |
| Recorded runtime environment | PyTorch 2.6.0+cu124, CUDA |

GMF and MLP are trained independently. NeuMF combines their representations, with an optional initialization from the pretrained branches. The MLP receives a 512-dimensional concatenated embedding and uses dense layers of 256, 128, and 64 units with ReLU activations.

Validation is performed on one randomly held-out training interaction per user. Epochs are selected using validation NDCG@10, not test metrics. The selected configurations are then refitted using the full official training set.

The 1M test split retains the authors' candidate items. In 156 rows, the target item also appeared in the negative list; its duplicate occurrence was removed before ranking. There are 99–100 unique evaluation candidates per user, including the target.

#### Test-set performance

| Model | HR@10 | NDCG@10 | Precision@10 | Recall@10 | MRR | MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| Item Popularity | 0.4531 | 0.2541 | 0.0453 | 0.4531 | 0.2166 | 0.1936 |
| GMF | 0.7012 | 0.4234 | 0.0701 | 0.7012 | 0.3530 | 0.3378 |
| MLP | 0.6934 | 0.4169 | 0.0693 | 0.6934 | 0.3465 | 0.3316 |
| NeuMF (scratch) | 0.6992 | 0.4203 | 0.0699 | 0.6992 | 0.3495 | 0.3344 |
| **NeuMF (pretrained)** | **0.7177** | **0.4369** | **0.0718** | **0.7177** | **0.3642** | **0.3500** |

The pretrained NeuMF achieved the highest values among the evaluated models. Its HR@10 of **71.77%** means that the held-out movie appeared in the top ten recommendations for **4,335 out of 6,040 users**. Pretraining improved HR@10 by **1.85 percentage points** and NDCG@10 by **1.65 percentage points** relative to NeuMF trained from scratch.

The selected epochs were 7 for GMF, 10 for MLP, 4 for NeuMF (scratch), and 0 for NeuMF (pretrained). Epoch 0 denotes the fused initialization from the trained GMF and MLP branches, before any additional SGD updates to NeuMF; it does not mean that the component networks were untrained.

## Comparison with the original NCF paper

Reference: He et al., *Neural Collaborative Filtering*, WWW 2017, **Table 2, MovieLens, 64 predictive factors**.

| Model | Metric | This implementation | Original paper | Difference (percentage points) |
|---|---|---:|---:|---:|
| NeuMF (scratch) | HR@10 | 69.92% | 70.50% | −0.58 |
| NeuMF (scratch) | NDCG@10 | 42.03% | 42.60% | −0.57 |
| NeuMF (pretrained) | HR@10 | 71.77% | 73.00% | −1.23 |
| NeuMF (pretrained) | NDCG@10 | 43.69% | 44.70% | −1.01 |

![Comparison of the recorded run with the original NCF paper](MovieLens-1M/phase1_ml1m_results/paper_comparison.webp)

All four benchmark scores are within 1.23 percentage points of the paper's reported values. This is an independent PyTorch reimplementation with closely comparable results, **not an exact replication**. Differences in implementation, validation, model selection, negative handling, tie-breaking, and numerical behavior may affect reproducibility. Results are from one seed; statistical significance was not assessed.

HR@10 and NDCG@10 are ranking metrics, not classification accuracy. With one relevant item per test user, Recall@10 equals HR@10 and Precision@10 equals HR@10 divided by 10. The experiments use sampled candidate sets, not full-catalog ranking. The two datasets also have different splits and candidate populations; their metric values should not be interpreted as a controlled dataset-size comparison.

## Training and validation

### Training loss

![BCE training loss by training stage](MovieLens-1M/phase1_ml1m_results/training_loss.webp)

### Validation ranking performance

![Validation HR and NDCG curves](MovieLens-1M/phase1_ml1m_results/validation_metrics.webp)

The CSV logs and plots provide the complete recorded learning curves. Validation ranking quality, rather than minimum training loss alone, determines the selected checkpoint.

## Repository structure

The experiments are organized in separate directories so their data, checkpoints, and results cannot be confused.

```text
Neural-Collaborative-Filtering-MovieLens/
├── README.md
├── .gitignore
├── MovieLens-Small/
│   ├── Phase1_MovieLens_NeuMF_MohammadAliLotfiKooshali.ipynb
│   ├── phase1_neumf_weights.pt
│   ├── README.txt                 # original MovieLens dataset terms
│   ├── ratings.csv                # MovieLens Small data (download if absent)
│   ├── movies.csv
│   ├── tags.csv
│   └── links.csv
├── MovieLens-1M/
│   ├── Phase1_MovieLens1M_NCF__MohammadAliLotfiKooshali.ipynb
│   ├── ncf_ml1m_data/             # downloaded locally; excluded from Git
│   │   ├── ml-1m.train.rating
│   │   ├── ml-1m.test.rating
│   │   └── ml-1m.test.negative
│   └── phase1_ml1m_results/
│       ├── experiment_config.json
│       ├── training_history.csv
│       ├── test_results.csv
│       ├── paper_comparison.csv
│       ├── gmf.pt
│       ├── mlp.pt
│       ├── neumf_scratch.pt
│       ├── neumf_pretrained.pt
│       ├── training_loss.webp
│       ├── validation_metrics.webp
│       └── paper_comparison.webp
└── report/
    ├── Phase1_Agentic_Recommender_Systems_Report_Updated.pdf
    └── Phase1_Agentic_Recommender_Systems_Report_Updated.docx
```

Data and checkpoint files are subject to their respective usage conditions. Files excluded from version control or withheld from public distribution can be generated locally. The layout above describes the intended experiment organization; the notebooks generate fresh result files (including PNG charts for MovieLens 1M) when rerun.

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Hamedlk80/Neural-Collaborative-Filtering-MovieLens.git
cd Neural-Collaborative-Filtering-MovieLens
```

### 2. Install dependencies

Create a Python virtual environment, activate it, and install the required packages:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib jupyter ipython torch
```

For GPU training, install a CUDA-enabled PyTorch build compatible with your GPU and driver using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The 1M notebook automatically selects CUDA when available; CPU training may take substantially longer.

### 3. Run Experiment 1 — MovieLens Small

1. Download [MovieLens Latest Small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) if the dataset is not already present.
2. Extract the four CSV files and the original dataset README into the `MovieLens-Small/` directory, next to the notebook. Do not add an extra nesting level.
3. Open the notebook with the experiment directory as the working directory and run all cells.

```bash
cd MovieLens-Small
jupyter notebook Phase1_MovieLens_NeuMF_MohammadAliLotfiKooshali.ipynb
```

The notebook reads the CSV filenames relative to its working directory, trains NeuMF, selects the best validation checkpoint, evaluates the test set, and generates movie recommendations.

### 4. Run Experiment 2 — MovieLens 1M

From the repository root:

```bash
cd MovieLens-1M
jupyter notebook Phase1_MovieLens1M_NCF__MohammadAliLotfiKooshali.ipynb
```

The notebook automatically downloads the exact NCF-formatted MovieLens 1M files from the authors' repository into `ncf_ml1m_data/` if they are missing. To download them manually, use:

- [Training interactions](https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/master/Data/ml-1m.train.rating)
- [Test interactions](https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/master/Data/ml-1m.test.rating)
- [Test negative candidates](https://raw.githubusercontent.com/hexiangnan/neural_collaborative_filtering/master/Data/ml-1m.test.negative)

Place all three files in that local directory. The raw GroupLens `ratings.dat` file is **not** a substitute for these prepared benchmark files.

The notebook records SHA-256 hashes of the dataset files, checks their expected dimensions, trains the models, evaluates their ranking performance, and saves checkpoints, CSV logs, a configuration JSON, and charts to `phase1_ml1m_results/`.

> Run notebooks independently. Re-running the MovieLens 1M notebook writes new outputs to its configured output directory; change `OUT_DIR` in its first code cell if you want to preserve the recorded results.

## Research report

The updated Persian Phase 1 report documents the theoretical background (classical recommender systems, NCF, GRU4Rec, SASRec, and BERT4Rec), both practical experiments, and the comparison with the NCF paper.

- [PDF report](report/Phase1_Agentic_Recommender_Systems_Report_Updated.pdf)
- [Editable Word report](report/Phase1_Agentic_Recommender_Systems_Report_Updated.docx)

## Datasets and usage terms

The MovieLens datasets are provided by **GroupLens Research** at the University of Minnesota. Review the original terms before downloading, using, or sharing them.

- [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) — [dataset usage terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html). The dataset may be redistributed under its original license conditions; retain its original README and attribution.
- [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) — [dataset usage terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt). Redistribution requires separate permission; the 1M data files should be obtained from the authors' repository and kept local rather than committed here.

The datasets are not owned by this project. Dataset terms apply independently of any license for the project code; no endorsement by GroupLens or the University of Minnesota is implied. Share trained checkpoints only where the applicable dataset and other usage terms permit it.

## References

1. He, X., Liao, L., Zhang, H., Nie, L., Hu, X., & Chua, T.-S. (2017). *Neural Collaborative Filtering*. Proceedings of the 26th International Conference on World Wide Web, 173–182. [DOI: 10.1145/3038912.3052569](https://doi.org/10.1145/3038912.3052569).
2. Harper, F. M., & Konstan, J. A. (2015). *The MovieLens Datasets: History and Context*. ACM Transactions on Interactive Intelligent Systems, 5(4), Article 19. [DOI: 10.1145/2827872](https://doi.org/10.1145/2827872).
3. [Original NCF implementation and benchmark files](https://github.com/hexiangnan/neural_collaborative_filtering).

## Author

**Mohammad Ali Lotfi Kooshali**  
Master's research — Artificial Intelligence, Computer Engineering  
[GitHub profile](https://github.com/Hamedlk80)
