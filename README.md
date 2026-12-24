# Iris Flower Classification with Azure Machine Learning

A small machine learning project that predicts the species of an Iris flower from its measurements. The same training script runs on a laptop or as a job in Azure Machine Learning.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.2-orange)
![MLflow](https://img.shields.io/badge/MLflow-2.15.1-blue)

## Overview

| | |
|---|---|
| **Problem** | Multi-class classification |
| **Input** | Sepal length, sepal width, petal length and petal width (cm) |
| **Output** | `setosa`, `versicolor` or `virginica` |
| **Dataset** | Iris, included with scikit-learn (150 flowers, 50 per species) |
| **Model** | Logistic Regression with standardised features |
| **Tracking** | MLflow |

## How it works

```mermaid
flowchart LR
    A[Iris dataset] --> B[80/20 split]
    B --> C[Scale and train]
    C --> D[Evaluate]
    D --> E[Save model]
    E --> F[Classify flowers.csv]
```

## Project structure

```text
iris-azure-ml/
├── train.py            # Trains, evaluates and saves the model
├── requirements.txt    # Python packages for running locally
├── conda.yml           # Environment for the Azure ML job
├── train-job.yml       # Azure ML job definition
├── flowers.csv         # Sample flowers to classify
├── request.json        # Sample request for a deployed endpoint
├── .gitignore          # Files Git should not track
└── README.md
```

## Run locally

You need Python 3.10 and Git.

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/iris-azure-ml.git
cd iris-azure-ml
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

**3. Install the packages and train**

```bash
pip install -r requirements.txt
python train.py
```

This creates:

- `outputs/model/`: the trained model in MLflow format
- `outputs/predictions.csv`: predictions for the flowers in `flowers.csv`

### Options

| Option | Default | Description |
|---|---|---|
| `--C` | `1.0` | Inverse regularisation strength |
| `--test-size` | `0.2` | Share of the data held back for testing |
| `--flowers` | `flowers.csv` | CSV of flowers to classify |
| `--output-dir` | `outputs` | Where results are saved |

Example: `python train.py --C 0.5 --test-size 0.3`

## Results

With the default settings, the model reaches **93.3% accuracy** on 30 test flowers.

| Species | Precision | Recall | F1-score |
|---|---|---|---|
| setosa | 1.00 | 1.00 | 1.00 |
| versicolor | 0.90 | 0.90 | 0.90 |
| virginica | 0.90 | 0.90 | 0.90 |

## Run in Azure Machine Learning

You need an Azure ML workspace, a compute cluster, and the Azure CLI with the `ml` extension.

1. In `train-job.yml`, change `cpu-cluster` to the name of your compute cluster.
2. Sign in and submit the job:

```bash
az login
az ml job create --file train-job.yml --resource-group <resource-group> --workspace-name <workspace>
```

The job's metrics and output files appear in Azure Machine Learning studio.

## Security

Credentials, virtual environments and trained models are excluded through `.gitignore`. Never commit keys, passwords or connection strings.
