# Payment Risk Lab
**A reproducible machine-learning classification project • Pestingo Learning Lab**

A prototype exploring imbalanced binary classification, out-of-time evaluation, and the tradeoff between missed simulated fraud labels and review workload. All events and labels are generated locally; no banking customer records, transaction feeds or private employer systems are involved.

![Payment Risk Lab evaluation dashboard](reports/evaluation_dashboard.png)

## Study design

**Question:** Can a model trained on fictional payment snapshots rank later simulated events better than a prior-only baseline, and what happens when we choose a review threshold on validation instead of using 0.5?

```text
seeded generator (18,000 fictional events)
      |
chronological split
      |-- Jan–Apr train: preprocess + fit three models
      |-- May validation: select model + choose threshold
      '-- Jun holdout: evaluate fixed choices
                 |
            metrics / charts / Streamlit demo
```

| Split | Events | Positive labels | Simulated prevalence |
|:--|--:|--:|--:|
| Training (Jan–Apr) | 12,053 | 684 | 5.67% |
| Validation (May) | 3,039 | 216 | 7.11% |
| Holdout (Jun) | 2,908 | 200 | 6.88% |

The nine input features are fictional transaction amount (ZAR), account age, pre-event payment and decline counts, hour, new-device and region-mismatch flags, channel and merchant category. Labels are sampled from an invented nonlinear risk equation with overlapping noisy distributions and a modest late-period intercept shift. There are no real customers or linked repeated account histories. Identifiers, event timestamps, and target labels never enter the feature matrix.

![Synthetic label distribution](reports/split_prevalence.png)

## Evidence

Reproduction with seed 2027 (Python 3.12 environment; NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0):

| Model | Validation AP | Holdout AP | Holdout ROC-AUC | Holdout Brier ↓ |
|:--|--:|--:|--:|--:|
| Prior-only baseline | 0.071 | 0.069 | 0.500 | 0.0642 |
| Logistic regression (selected) | **0.227** | 0.168 | 0.676 | 0.0616 |
| Random forest | 0.213 | 0.183 | 0.673 | 0.0615 |

AP = average precision (more informative than accuracy for imbalanced labels). Brier is the mean squared probability error (lower is better). The constant prior baseline's AP equals holdout prevalence.

Logistic regression is selected by validation AP. Random forest happens to have higher holdout AP, but the held-out results **do not retrospectively change** the choice.

### Illustrative review policy

Minimize `5 × false negatives + 1 × false positives` on validation only, over a fixed threshold grid. These are arbitrary example units, not bank loss or monetary cost.

| Holdout result | Selected threshold | Default 0.5 |
|:--|--:|--:|
| Threshold | 0.125 | 0.500 |
| Recall | 25.5% | 0.5% |
| Precision | 25.4% | 50.0% |
| Flagged events | 201 | 2 |
| Missed positive labels | 149 | 199 |
| Illustrative cost / 1,000 events | 307.77 | 342.50 |

The model improves rank ordering over the synthetic prior baseline, but misses **149 of 200** positive labels at the chosen threshold. That is an honest limitation, not a production-ready result. A higher review capacity or different costs would require a new validation objective. All flags are only simulated review decisions.

## Run locally

```bash
python -m venv .venv
# Activate: source .venv/bin/activate (Linux/macOS)
# PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py
python -m unittest discover -s tests -v
streamlit run app.py
```

The demo builds the same validation-selected training pipeline in memory (no API keys, model downloads or serialized models). It offers an experiment dashboard and a form to score invented feature combinations. Never input real financial or customer information.

### Open in Colab

[Open the notebook in Colab](https://colab.research.google.com/github/Pestingo/Payment-Risk-ML/blob/main/notebooks/payment_risk_lab.ipynb) and Run all (or upload the notebook to Colab). The standalone notebook embeds the exact data and experiment functions; no repository clone or GPU required. Regenerate it from source with `python build_notebook.py`.

### Host the demo

Deploy the GitHub repository on Streamlit Community Cloud, selecting `app.py` as the entry point. Dependencies come from `requirements.txt`. The UI requires no secrets or external services. Availability and resource limits depend on the hosting service. No cloud deployment is claimed until the app has actually been deployed and checked.

## Repository map

| File | Purpose |
|:--|:--|
| `synthetic_data.py` | Seeded data generator and chronological split |
| `train.py` | Preprocessing, comparison, validation threshold, holdout metrics and plots |
| `app.py` | Interactive Streamlit simulation |
| `reports/metrics.json` | Actual reproducible evaluation results |
| `reports/validation_thresholds.csv` | Validation threshold sweep |
| `notebooks/payment_risk_lab.ipynb` | Self-contained Colab-ready lab |
| `tests/` | Six integrity/evaluation tests and one Streamlit form smoke test |
| `.github/workflows/check.yml` | GitHub CI smoke checks |

## Limitations and responsible use

- Synthetic labels depend on our assumed generator, not observed or adjudicated fraud. Performance does not transfer to any real bank or actual fraudulent event.
- Simulated prior counts are assumed to be available before a transaction; a real implementation would validate point-in-time joins, temporal leakage, account grouping, data access rules and independent outcome labels.
- Neither the classifier nor threshold has been externally validated for calibration, fairness, stability or financial impact. Input combinations outside the generator's support may be unreliable.
- The test period is used only for reporting; any changes based on the test require a fresh final holdout.
- This is an educational prototype. No real financial decisions, alerts or funds are processed. Streamlit inputs are ephemeral; no customer-data collection is implemented.

**Portfolio context:** AI-assisted learning project prepared for Pester Mbhetse's portfolio. Study and reproduce the experiment before discussing it in an interview. No real-world fraud-detection deployment or personally observed bank outcome is claimed.
