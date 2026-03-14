# 🏀 March Machine Learning Mania 2026: Prediction Model

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black?style=for-the-badge&logo=flask)
![XGBoost](https://img.shields.io/badge/XGBoost-Calibrated-orange?style=for-the-badge)
![Kaggle](https://img.shields.io/badge/Kaggle-Ready-20BEFF?style=for-the-badge&logo=Kaggle)

**Developed by:** Sahrul Adicandra Effendy  
*Mahasiswa Teknologi Sains Data, Universitas Airlangga*

---

## 📖 Overview

A comprehensive, end-to-end Machine Learning pipeline and interactive Flask Dashboard for the **Kaggle March Machine Learning Mania 2026** competition. This project predicts the probability of every possible NCAA Division I basketball tournament matchup (Men's and Women's) using historical statistical data, dynamic Elo ratings, and consensus expert rankings.

## 🚀 Key Features

*   **Isotonic Calibrated XGBoost**: Core prediction engine achieving highly calibrated win probabilities (Brier Scores: Men's 0.0940, Women's 0.0624).
*   **Vectorized Feature Engineering**: Capable of generating over 650,000 matchup features in under 4 seconds.
*   **Dynamic Elo Rating System**: Built-from-scratch algorithm incorporating home-court advantages and seasonal mean reversions.
*   **Massey Ordinals Integration**: Leverages an ensemble of expert ranking systems (KenPom, Sagarin, etc.) for the Men's tournament.
*   **Premium Web Dashboard**: A Flask-based interactive UI with dark mode, glassmorphism aesthetics, glowing radial gradients, and real-time prediction search.

## 🏗️ Project Structure

```text
march-machine-learning-mania-2026/
├── app/                      # Flask dashboard application
│   ├── static/style.css      # Premium UI styling 
│   ├── templates/            # HTML templates (index, model, predictions)
│   ├── __init__.py
│   └── routes.py             # Route handlers & API endpoints
├── data/                     # Data folder (add your Kaggle CSVs here)
├── outputs/                  # Generated submission CSVs & metrics
├── pipeline/                 # Core ML engine
│   ├── data_loader.py        # Dataset merging & season stats
│   ├── feature_engineering.py# Elo, Massey, Vectorized Diff Features
│   └── model.py              # XGBoost, Calibration, SciPy Weights
├── run_app.py                # Command to start the web dashboard
├── run_pipeline.py           # Command to execute the ML pipeline
└── requirements.txt          # Python dependencies
```

## ⚙️ How to Run

1.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Add Kaggle Data**
    Ensure all required Kaggle `CSV` files (e.g., `MRegularSeasonCompactResults.csv`, `MNCAATourneySeeds.csv`) are placed directly into the `data/` directory.
3.  **Run the Prediction Pipeline**
    This will process the data, train the models, evaluate Brier Scores, and generate `submission_stage1.csv` and `submission_stage2.csv` in the `outputs/` folder.
    ```bash
    python run_pipeline.py
    ```
4.  **Launch the Dashboard**
    Start the local Flask server to interact with the visualizations and prediction search engine.
    ```bash
    python run_app.py
    ```
    Open your browser to `http://localhost:5000`.

## 🧠 Modeling Strategy

The prediction strategy relies entirely on **Difference-Based Features** between Team A and Team B.
Instead of predicting abstract win potentials, the model learns the *gap* in performance metrics:
1.  `AvgOrdinalRankDiff`: Consensus gap of expert algorithms.
2.  `SeedNumDiff`: Tournament hierarchy gap.
3.  `EloDiff`: Historical performance gap.
4.  `OffEffDiff` / `DefEffDiff`: In-game efficiency metric gaps.

The base `XGBClassifier` is wrapped in `CalibratedClassifierCV` (Isotonic method). Finally, `scipy.optimize.minimize` dynamically calculates the optimal Brier Score out-of-fold, demonstrating that the calibrated ensemble heavily favors XGBoost over baseline linear models.

## 🤝 Contact

**Sahrul Adicandra Effendy**  
[GitHub Profile](https://github.com/addaan1) | Universitas Airlangga
