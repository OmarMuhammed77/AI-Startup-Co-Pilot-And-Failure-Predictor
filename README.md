# AI Startup Co-Pilot & Failure Predictor 
An AI-powered platform for predicting startup failure risk using machine learning, analyzing key risk factors, and providing data-driven insights to support better business decisions.
## Multiclass classification
Predicts a startup's status: operating, closed, acquired or ipo.
- Model: LightGBM with softened class weights, tuned with randomized search
- Test macro-F1: 0.50 (always-"operating" baseline: 0.22), macro ROC-AUC: 0.85
- Run order: Notebooks/01_EDA → 02_data_cleaning_and_preprocessing → 03_multiclass_modeling
- Install: pip install -r requirements.txt
