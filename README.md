# Human Activity Recognition

Smartphone accelerometer/gyroscope activity classification across 6 activities on the UCI HAR dataset.

## Project Architecture

```text
human-activity-recognition-ml/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** UCI Human Activity Recognition (HAR)
- **Source:** OpenML `har` v1 (10,299 smartphone sensor windows, 561 time/frequency features)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Rows:** `10299`
- **N Cols:** `562`
- **N Classes:** `6`
- **Missing Values:** `0`
- **Class Distribution:** `{'0': 1722, '1': 1544, '2': 1406, '3': 1777, '4': 1906, '5': 1944}`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `HistGradientBoosting`

| Model | accuracy | precision | recall | f1 |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.9854 | 0.9855 | 0.9854 | 0.9854 |
| RandomForest | 0.9796 | 0.9796 | 0.9796 | 0.9796 |
| HistGradientBoosting | 0.9927 | 0.9927 | 0.9927 | 0.9927 |

## Visualizations

### Confusion Matrix
![confusion_matrix](reports/figures/confusion_matrix.png)

### Eda Class Distribution
![eda_class_distribution](reports/figures/eda_class_distribution.png)

### Eda Correlation Heatmap
![eda_correlation_heatmap](reports/figures/eda_correlation_heatmap.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/human-activity-recognition-ml.git
cd human-activity-recognition-ml
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Controlled waist-mounted smartphone placement may differ from pocket/hand positions.
- Pre-computed 561-feature windows obscure raw 50Hz signal temporal dynamics.

## Future Improvements

- Train a 1D-CNN or BiLSTM directly on raw 3-axis accelerometer/gyroscope windows.
- Quantize model for on-device wearable inference.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-30`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
