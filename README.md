# Post-Fire Habitat Recovery: Predicting Agile Antechinus (*Antechinus agilis*) Presence

- **Student Name:** `[Your Name & Surname]`
- **Student Number:** `[Your Student Number]`
- **Deployed App URL:** `[Your Streamlit Community Cloud URL, e.g. https://....streamlit.app]`

## Project Overview

This interactive Streamlit application walks through a complete, leakage-free machine learning classification workflow on post-fire wildlife trapping data. Using a **Random Forest Classifier** (`70/30` train/test split, `random_state=42`), the app predicts whether the **Agile Antechinus (*Antechinus agilis*)**—a small carnivorous Australian marsupial—is captured at a forest trap site based on wildfire history, distance from the fire boundary, terrain topography, and co-occurring Bush Rat (*Rattus fuscipes*) activity.

### Why It Matters
As climate change increases wildfire frequency and severity, wildlife conservationists and forest managers need data-driven tools to identify which landscape refuges and topographic features (such as wet gullies and unburnt edges) support small mammal survival and post-fire recolonization.

## Dataset

- **Dataset:** *Data from: Where do animals come from during post-fire population recovery? Implications for ecological and genetic patterns in post-fire landscapes* (`Trap_level_trapping_data.csv`, saved locally as `data/antechinus_trapping.csv`)
- **Size:** 3,380 trap-session rows × 30 raw columns (17 predictive features + 1 binary target `Aag_Presence` used for modelling)
- **Target Variable:** `Aag_Presence` (`Captured` if `Aag > 0` [411 rows], `Not Captured` if `Aag == 0` [2,969 rows])
- **Source & License:**
  - Zenodo: https://zenodo.org/records/4943452
  - Dryad DOI: https://doi.org/10.5061/dryad.k47b2
  - License: CC0 1.0 Universal (Public Domain Dedication)

## Repository Structure

```text
├── app.py                        # Main 6-tab Streamlit application
├── requirements.txt              # Python dependencies for local & Streamlit Cloud deployment
├── data/
│   └── antechinus_trapping.csv   # Trap-level Antechinus agilis dataset (from Zenodo 4943452)
├── assets/
│   └── antechinus_agilis.jpg     # Agile Antechinus photo (Mel Williams, CC BY 2.0)
└── README.md                     # Project documentation, references, and AI use statement
```

## How to Run Locally

1. Clone the repository and navigate to the project directory:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```
2. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## References

1. Banks, S. C., McBurney, L., Blair, D., Davies, I. D., & Lindenmayer, D. B. (2016). *Data from: Where do animals come from during post-fire population recovery? Implications for ecological and genetic patterns in post-fire landscapes* [Dataset]. Dryad / Zenodo. https://doi.org/10.5061/dryad.k47b2 | https://zenodo.org/records/4943452
2. Banks, S. C., Davies, I. D., & Cary, G. J. (2017). When can refuges mediate the genetic effects of fire regimes? A simulation study of the effects of topography and weather on neutral and adaptive genetic diversity in fire-prone forests / *Ecography*. https://doi.org/10.1111/ecog.02251
3. Scikit-learn documentation: `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `RandomForestClassifier`. https://scikit-learn.org/stable/
4. Streamlit documentation: `st.tabs`, `st.form`, `st.cache_data`, `st.cache_resource`. https://docs.streamlit.io/
5. Agile Antechinus (*Antechinus agilis*) photograph: Mel Williams (CC BY 2.0), via Wikimedia Commons. https://commons.wikimedia.org/wiki/File:Agile_Antechinus_(Antechinus_agilis)_on_cloth,_close-up_from_front.jpg

## AI Use Statement

In accordance with Section 6 (Academic Integrity) of the project guidelines:
- **AI Tool Used:** Gemini (Antigravity coding assistant).
- **Parts Assisted:** Structuring the 6-tab Streamlit layout (`app.py`), locating and verifying the open-access *Antechinus agilis* dataset on Zenodo, and implementing the leakage-free `scikit-learn` `Pipeline` (`OneHotEncoder` + `RandomForestClassifier` with a 70/30 split).
- **Verification:** All generated code, dataset columns, leakage exclusions, preprocessing choices, and model accuracy/error outputs were reviewed, executed locally, and verified against the course project requirements.
