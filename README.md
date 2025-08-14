# creditcard-fraud-pyspark
End-to-end credit card fraud detection pipeline with PySpark + MLlib, optional Streamlit/Flask/React frontend.
Scalable Data Intelligence Platform with PySpark — Credit Card Fraud Detection

Overview
--------
This project implements an end-to-end big data analytics and machine learning platform for detecting credit card fraud using Apache Spark (PySpark).
It processes large-scale datasets (>1 GB), applies feature engineering, trains and evaluates ML models (Logistic Regression and RandomForest), and deploys an interactive Streamlit frontend for predictions and visualization.

Project Structure
-----------------
Project_creditcard_Final_Complete.ipynb   # PySpark notebook: ingestion → ML pipeline → evaluation
artifacts/                                # Saved PySpark models (model_lr or model_rf)
    model_rf/                             # Example saved best model
app.py                                    # Streamlit app (supports PySpark or sklearn .pkl fallback)
fraud_detector_lr.pkl                     # Scikit-learn model (optional fallback)
sample_fraud_data.csv                     # Example CSV for testing predictions
sample_two_transactions.csv               # 1 legit + 1 fraud test file
sample_multiple_transactions.csv          # 12 mixed transactions
V1_V28_Guide.pdf                           # Explanation guide for anonymized features
README.txt                                 # Project documentation

Requirements
------------
- Python 3.8+
- Apache Spark 3.x with PySpark
- Streamlit
- pandas, numpy, matplotlib, seaborn, scikit-learn, joblib

Install dependencies:
pip install pyspark streamlit pandas numpy matplotlib seaborn scikit-learn joblib

How to Run
----------
1. Train and Save the Model
   - Open Project_creditcard_Final_Complete.ipynb in Jupyter or VSCode.
   - Set DATA_PATH to your dataset file (CSV or Parquet).
   - Run all cells — it will:
       Load and process the data
       Perform feature engineering
       Train Logistic Regression and RandomForest models
       Evaluate them
       Save the best model to ./artifacts/model_rf or ./artifacts/model_lr

2. Run the Streamlit App
   - You can use the PySpark model from ./artifacts or the fallback sklearn .pkl:
     streamlit run app.py
   - Modes:
       Manual Input — enter transaction details one by one
       Upload CSV — upload a batch of transactions for scoring

3. Testing with Sample Data
   - sample_fraud_data.csv — 50 rows, ~5% fraud
   - sample_two_transactions.csv — 1 legit + 1 fraud
   - sample_multiple_transactions.csv — 12 transactions, mixed

Visualizations in the Notebook
------------------------------
- Class distribution plot
- Transaction amount distribution (log scale)
- Amount by class (KDE plot)
- Correlation heatmap of V1–V28 + Amount
- Feature space scatter plot (V1 vs V2)

Feature Explanation
-------------------
V1–V28 are anonymized PCA-transformed features of the original transaction data.
See V1_V28_Guide.pdf for a plain-language explanation.

Future Enhancements
-------------------
- Add real-time streaming ingestion from Kafka
- Hyperparameter tuning with CrossValidator
- Deploy as a web API for integration with other systems

License
-------
This project is for educational and demonstration purposes only. Synthetic data is used to protect privacy.
