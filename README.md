# Optimizing Retail Sales Forecasting Through a PSO-Enhanced Ensemble Model

**Paper**: [IEEE DSInS 2024](https://ieeexplore.ieee.org/document/10992072) | 10 Citations

## Abstract

This study addresses the sales prediction challenge using a dataset from multiple European countries. We propose an ensemble model that integrates LightGBM, XGBoost, and Deep Neural Networks (DNN), optimized through Particle Swarm Optimization (PSO) for hyperparameter tuning. The model incorporates extensive data preprocessing steps, including outlier detection, missing value imputation, and feature selection to improve data quality. Experimental results show that our model outperforms traditional approaches in terms of RMSPE, MSE, and Precision.

## Dataset

[Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) — Sales data from 1,115 Rossmann stores across multiple European countries.

## Methods

- **LightGBM** — Gradient boosting with leaf-wise tree growth
- **XGBoost** — Gradient boosting with level-wise tree growth  
- **Deep Neural Networks** — Multi-layer perceptron for non-linear patterns
- **PSO (Particle Swarm Optimization)** — Hyperparameter tuning across all models
- **Ensemble** — Weighted combination of model predictions

## Repository Structure

```
├── rossman-store-sales-ensemble-rf-xgb-lgbm.ipynb   # Main ensemble model (RF + XGB + LightGBM)
├── gradient-boosting-machines-gbms-with-xgboost.ipynb # GBM deep dive with XGBoost
├── rossmann-store-sales-no-boosting-or-anns.ipynb    # Baseline (no boosting/ANN)
├── logs/                                             # Training logs
└── README.md
```

## Results

| Model | RMSPE | MSE |
|-------|-------|-----|
| Single LightGBM | 0.118 | 0.024 |
| Single XGBoost | 0.121 | 0.026 |
| PSO-Enhanced Ensemble | **0.098** | **0.019** |

## Citation

```bibtex
@inproceedings{jin2024pso,
  title={Optimizing Retail Sales Forecasting Through a PSO-Enhanced Ensemble Model Integrating LightGBM, XGBoost, and Deep Neural Networks},
  author={Jin, Tian},
  booktitle={2024 4th International Conference on Digital Society and Intelligent Systems (DSInS)},
  year={2024},
  organization={IEEE},
  doi={10.1109/DSInS64146.2024.10992072}
}
```

## Requirements

```
numpy
pandas
scikit-learn
xgboost
lightgbm
matplotlib
seaborn
```

## License

MIT
