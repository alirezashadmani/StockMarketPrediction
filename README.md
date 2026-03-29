# Stock Market Prediction with Deep Learning & ML

Predict whether stock prices will go **up** or **down** using candlestick chart images and multiple classification models.

## Overview

This project converts OHLCV (Open-High-Low-Close-Volume) stock data into candlestick chart images,
then trains image classifiers to predict price direction. It supports:

| Model | Type | Architecture |
|---|---|---|
| **DeepCNN** | Deep Learning | 4-block CNN |
| **ResNet50** | Deep Learning | 50-layer Residual Network |
| **VGG16** | Deep Learning | 16-layer VGG |
| **VGG19** | Deep Learning | 19-layer VGG |
| **Random Forest** | Traditional ML | Ensemble of decision trees |
| **KNN** | Traditional ML | K-Nearest Neighbors |

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the GUI

```bash
python app.py
```

The GUI provides a complete workflow:
1. **Download Data** — Fetch stock data from Yahoo Finance
2. **Preprocess** — Generate candlestick images and labels
3. **Train Model** — Select a model, configure hyperparameters, and train
4. **View Results** — Metrics displayed in the log panel

### 3. Command-Line Usage

Each module can also be used independently:

#### Download data
```bash
python -m utils.data_downloader -t AAPL -sd 2000-01-01 -ed 2024-12-31
```

#### Create candlestick images
```bash
python -m preprocessing.candlestick -i stockdatas/AAPL_training.csv -l 20 -d 50 -t training
```

#### Create labels
```bash
python -m preprocessing.labeling -i stockdatas/AAPL_training.csv -l 20
```

#### Train DeepCNN
```bash
python -m models.deep_cnn -i dataset/dataset_AAPL_20_50 -e 50 -d 50 -b 8
```

## Project Structure

```
stock_market_prediction/
├── app.py                      # Tkinter GUI application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── models/
│   ├── deep_cnn.py             # DeepCNN model (TF2)
│   ├── resnet50.py             # ResNet50 model (TF2)
│   ├── vgg16.py                # VGG16 model (TF2)
│   ├── vgg19.py                # VGG19 model (TF2)
│   ├── random_forest.py        # Random Forest (sklearn)
│   ├── knn.py                  # KNN (sklearn)
│   └── metrics.py              # Shared evaluation metrics
├── preprocessing/
│   ├── candlestick.py          # OHLCV → candlestick chart images
│   ├── labeling.py             # Binary label generation
│   └── dataset_generator.py    # Organize images into train/test dirs
├── utils/
│   ├── dataset_loader.py       # Image loader for CNN models
│   ├── dataset_loader_flat.py  # Flattened loader for RF/KNN
│   └── data_downloader.py      # Yahoo Finance data fetcher
└── stockdatas/                 # Stock CSV files
```

## Performance Metrics

| Metric | Description |
|---|---|
| **Accuracy** | Overall prediction correctness |
| **Specificity** | True negative rate |
| **Sensitivity** | True positive rate (recall) |
| **MCC** | Matthews Correlation Coefficient |
| **F1** | Harmonic mean of precision and recall |

## Citation

Based on the research paper:
```
@misc{1903.12258,
  Author = {Rosdyana Mangir Irawan Kusuma et al.},
  Title = {Using Deep Learning Neural Networks and Candlestick Chart Representation to Predict Stock Market},
  Year = {2019},
  Eprint = {arXiv:1903.12258},
}
```
