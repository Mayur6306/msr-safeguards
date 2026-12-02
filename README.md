# Safeguards in Gitskills

This project studies safeguards in AI agent skills using the Gitskills dataset. We examine the types of safeguards present and their relationships with bundled scripts, skill reuse, and repository characteristics.

## Dataset

The GitSkills dataset was obtained from Hugging Face.

Dataset revision: ebab17454a7c236f8f26b183567f1a126f42e3f8

We classify skills into six safeguard categories:

- Authorization
- Verification
- Operational Restriction
- Security and Privacy
- Logging and Audit
- Recovery and Rollback

## Project Structure

| File/Folder | Description |
|---|---|
| `data/` | Datasets, samples, annotations, and classifications |
| `notebooks/` | Notebooks |
| `scripts/preprocess.py` | Dataset preprocessing script |

## Setup

This project uses Python 3.12 and uv for dependency management.

Install the dependencies:

```bash
uv sync --locked
```

## Notebooks

| Notebook | Description |
|---|---|
| `01_exploration.ipynb` | Explore GitSkills dataset |
| `02_preprocessing.ipynb` | Examine preprocessed data |
| `03_sampling.ipynb` | Create samples |
| `04_classification.ipynb` | Classify skills into safeguard categories |
| `05_evaluation.ipynb` | Evaluate classification performance |
| `06_analysis.ipynb` | Perform statistical analysis |

## Reproducing the Results

To preprocess the dataset, run:

```bash
uv run --locked python scripts/preprocess.py
```

Run the notebooks in numerical order.
