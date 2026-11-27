# CAGPRE

**Context-Aware Generative Framework for Plausible Range Estimation**

Official implementation for the manuscript:
> **Context-Aware Plausibility Assessment of Clinical Measurements Using Conditional Generative Models: A Large-Scale Evaluation on Danish Health Registry Data**

CAGPRE formulates clinical data-quality validation as a **context-specific plausible range estimation** problem. Using a residual Conditional Variational Autoencoder (CVAE) with cyclical KL annealing, CAGPRE learns the conditional distribution of a numerical clinical measurement given an individual patient's demographic and clinical context. At inference time, **Generative Quantile Estimation (GQE)** derives explicit lower and upper plausible bounds, while Kernel Density Estimation (KDE) over the generated samples produces a continuous implausibility score. Context-cached inference enables scalability to tens of millions of records.

---

## Repository Structure

```text
CAGPRE/
├── data/
│   └── ground_truth/          # Expert-defined plausible range tables (5 variables)
├── scripts/
│   ├── generate_synthetic.py  # Generates controlled semi-synthetic benchmark datasets
│   ├── run_synthetic.py       # Training, tuning, and baseline comparison (semi-synthetic)
│   └── run_real_world.py      # Training, tuning, comparison, scalability, and scoring (real-world)
├── src/cagpre/
│   ├── baselines/             # Statistical, ML, and neural anomaly detection baselines
│   ├── engines/               # Shared preprocessing, OMOP data loading, and evaluation metrics
│   └── experiments/           # Core residual CVAE, GQE, and experiment pipelines
├── tests/                     # Unit and structure tests
├── .env.example               # Template for OMOP database and directory configuration
├── LICENSE                    # MIT License
├── pyproject.toml             # Package configuration
└── requirements.txt           # Python dependencies
```

---

## Clinical Variables

The framework is evaluated on five clinical measurements:

| CLI Variable | Clinical Measurement | Ground-Truth Reference File |
| :--- | :--- | :--- |
| `SBP` | Systolic blood pressure | `data/ground_truth/SBPGT.csv` |
| `DBP` | Diastolic blood pressure | `data/ground_truth/DBPGT.csv` |
| `PR` | Pulse rate | `data/ground_truth/PRGT.csv` |
| `CH` | HDL cholesterol | `data/ground_truth/CHGT.csv` |
| `GLUCOSE` | Glucose | `data/ground_truth/GlucoseGT.csv` |

---

## Installation

### 1. Clone the repository

```bash
git clone [https://github.com/yeasmin62/CAGPRE.git](https://github.com/yeasmin62/CAGPRE.git)
cd CAGPRE
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv venv
```

Activate the environment:

* **Linux / macOS:** `source venv/bin/activate`
* **Windows (Git Bash):** `source venv/Scripts/activate`

Install the required packages:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Configuration

### Semi-synthetic experiments (publicly reproducible)

No external database is required. Default paths point directly to the included expert-defined reference tables and generated benchmark directory:

```ini
CAGPRE_GT_DIR=data/ground_truth
CAGPRE_SYNTHETIC_DIR=synthetic_data
```

### Real-world experiments (restricted OMOP CDM data)

Real-world evaluation requires authorized access to clinical data stored in an OMOP Common Data Model (CDM) PostgreSQL database. Copy `.env.example` to `.env` and populate your local credentials:

```bash
cp .env.example .env
```

```ini
OMOP_DB_HOST=localhost
OMOP_DB_PORT=5432
OMOP_DB_NAME=your_omop_database
OMOP_DB_USER=your_username
OMOP_DB_PASSWORD=your_password

CAGPRE_GT_DIR=data/ground_truth
CAGPRE_SYNTHETIC_DIR=synthetic_data
```

*Never commit `.env`, database credentials, or patient-level records to version control.*

---

## Running Experiments

Run all commands from the repository root.

### 1. Generate the semi-synthetic benchmark

```bash
python scripts/generate_synthetic.py
```

This creates fixed 70/15/15 train/validation/test CSV datasets (`synthetic_<VARIABLE>.csv`) under `synthetic_data/` for all five variables, including controlled context-dependent plausibility errors, unit-confusion errors, sporadic entry errors, and abnormal-but-plausible non-error cases.

### 2. Run semi-synthetic experiments

Replace `SBP` with `DBP`, `PR`, `CH`, or `GLUCOSE` to evaluate other variables.

**Tune hyperparameters with Optuna:**

```bash
python scripts/run_synthetic.py --variable SBP --mode tune --n-trials 10
```

**Train CAGPRE:**

```bash
python scripts/run_synthetic.py --variable SBP --mode train --epochs 80
```

**Compare CAGPRE against all baselines** (Global IQR, Isolation Forest, Local Outlier Factor, Standard Autoencoder, Vanilla VAE, and Transformer Autoencoder):

```bash
python scripts/run_synthetic.py --variable SBP --mode compare
```

### 3. Run real-world experiments (OMOP CDM)

**Tune hyperparameters:**

```bash
python scripts/run_real_world.py --dataset real --variable SBP --mode tune --n-trials 10
```

**Compare CAGPRE and baseline methods:**

```bash
python scripts/run_real_world.py --dataset real --variable SBP --mode compare
```

**Evaluate computational scalability:**

```bash
python scripts/run_real_world.py --dataset real --variable SBP --mode scalability
```

---

## Key Command-Line Options

Run `python scripts/run_synthetic.py --help` or `python scripts/run_real_world.py --help` for the complete list of arguments.

| Option | Description | Default |
| :--- | :--- | :--- |
| `--variable` | Target clinical variable (`SBP`, `DBP`, `PR`, `CH`, `GLUCOSE`) | `SBP` (synthetic) / required (real) |
| `--mode` | Execution mode (`train`, `tune`, `evaluate`, `compare`, `preview`, plus `scalability`, `topk`, `generate_ranges`, `fetch_data` for real-world) | `compare` (synthetic) / required (real) |
| `--dataset` | `simulated` or `real` | `simulated` (synthetic) / required (real) |
| `--epochs` | Maximum training epochs | `80` |
| `--batch-size` | Mini-batch size | `1024` |
| `--hidden-dim` | Hidden layer width in residual blocks | `256` |
| `--latent-dim` | Latent space dimensionality | `16` |
| `--num-layers` | Number of encoder/decoder layers | `2` |
| `--beta` | Maximum cyclical KL annealing weight | `0.1` |
| `--n-samples` | Monte Carlo sample size ($N_s$) for GQE | `1000` |
| `--alpha` | Miscoverage rate ($\alpha$) for quantile boundaries | `0.005` |
| `--encoding-type` | Categorical context encoding (`onehot` or `embedding`) | `onehot` |
| `--n-trials` | Number of Optuna tuning trials | `10` |
| `--seed` | Random seed for reproducibility | `42` |
| `--save-dir` | Output directory for checkpoints and CSV results | `artifacts_simulated` / `artifacts_residual` |

---

## Tests

Run the test suite from the repository root:

```bash
python -m pytest tests/
```

---

## Data Availability and Ethics

* **Clinical data:** The Danish National Health Registry (DNHR) datasets used in this study are not publicly available due to GDPR and national data-protection restrictions. Access requires authorization from the Danish Health Data Authority.
* **Synthetic data & reference tables:** The complete semi-synthetic data generator and the expert-defined plausible range tables (`data/ground_truth/`) are included in this repository to support independent verification and reproducibility.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Citation

If you use this codebase or reference tables in your work, please cite the accompanying manuscript (currently under review):

> Akter, Y. A., Baech, J., Proietti, R., Abelló, A., Jovanovic, P., Hose, K., Dahl, S. C., Vesteghem, C., Bøgsted, M., Sagi, T., & The ARISTOTELES Consortium. *Context-Aware Plausibility Assessment of Clinical Measurements Using Conditional Generative Models: A Large-Scale Evaluation on Danish Health Registry Data.* Manuscript under review.

A finalized BibTeX entry will be added upon publication.