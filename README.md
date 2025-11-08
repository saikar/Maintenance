
# Predictive Maintenance Dashboard (Streamlit) - C-MAPSS FD001-ready

This repo contains a Streamlit dashboard scaffold tailored for the NASA C-MAPSS turbofan dataset (FD001).
Files included (created by the assistant):
- `dashboard_app.py` - initial generic scaffold (already present)
- `dashboard_cmapss_streamlit.py` - enhanced Streamlit app with C-MAPSS parsing and unit-level dashboards
- `requirements.txt` - Python dependencies
- `README.md` - this file

## How to run locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the app (example uses the C-MAPSS-aware app):
   ```bash
   streamlit run /mnt/data/dashboard_cmapss_streamlit.py
   ```
3. In the app sidebar, set the paths to your `train_FD001.txt`, `test_FD001.txt`, and `RUL_FD001.txt` (if available).

## Notes
- The app will compute true RUL for train data and merge test RUL if provided.
- If you have a saved model (joblib), you can point the app to it in the sidebar and it will generate model predictions and SHAP explainability if possible.
- This is scaffold code and may require small adjustments to match column names or custom preprocessing used in your notebook.
