# symptom-based-diagnosis

**Disease Detection from Symptoms** — 3rd year project

## Team
- Ayush Patil
- Chinmay Raut
- Pushpak Patil

**College:** St. John college of engineering and management

## Classroom demo

This team project uses synthetic symptom records to practise classification and build a Streamlit interface. Use fictional inputs only. The labels and built-in chat responses have no clinical validation.

## Train before opening the app

The checked-in model file is a one-byte placeholder. In a fresh working copy, activate a Python environment and run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python src/train_model.py
python -m streamlit run src/app_streamlit.py
```

Training writes both files in `models/`, replacing local copies. Load only artifacts you trained yourself. The data generator is optional and is unnecessary for this walkthrough.

## How the pieces fit

- [Training](src/train_model.py) reads `data/dataset.csv`, separates the disease label and fits a random forest on 16 features. It reports metrics on a stratified 20% holdout and saves the model and label encoder.
- [The interface](src/app_streamlit.py) prefers `data/dataset_updated.csv`, which includes five additional features. It builds input columns in the trained model's order.
- The chat section uses predefined responses. The synthetic holdout measures performance on the example data only.

## Checks

Before training, expect a setup message. After training, confirm the form has 16 feature checkboxes and accepts a fictional example without a column-count error. A useful next step is an automated test for both CSV schemas.

The license file contains a heading only. Reuse terms need confirmation.
