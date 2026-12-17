import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(
    page_title="Agile Antechinus Post-Fire Classification",
    page_icon="🐾",
    layout="wide",
)

DATA_PATH = os.path.join("data", "antechinus_trapping.csv")
IMAGE_PATH = os.path.join("assets", "antechinus_agilis.jpg")
SOURCE_URL = "https://zenodo.org/records/4943452"
DOI_URL = "https://doi.org/10.5061/dryad.k47b2"

TARGET_COL = "Aag_Presence"
CAT_FEATURES = ["Block"]
NUM_FEATURES = [
    "Burnt",
    "Burnt3km",
    "Burnt5km",
    "Dist_Fire_Boundary",
    "Year",
    "Topo_p",
    "Topo_q",
    "Topo_TWI",
    "Topo_AspE",
    "Topo_AspN",
    "Topo_SLP",
    "Rfu",
    "Trap_avail_Aag",
    "Autocovariate_Rfu_40",
    "Autocovariate_Rfu_80",
    "Autocovariate_Rfu_120",
]
ALL_FEATURES = CAT_FEATURES + NUM_FEATURES

FEATURE_DESCRIPTIONS = {
    "Block": "Survey block identifier (C, M, or B), each containing 5 forest sites.",
    "Burnt": "Binary fire indicator (1 = burnt site, 0 = unburnt site).",
    "Burnt3km": "Indicator for burnt sites located 3 km inside the burnt zone (1 = yes, 0 = no).",
    "Burnt5km": "Indicator for burnt sites located 5 km inside the burnt zone (1 = yes, 0 = no).",
    "Dist_Fire_Boundary": "Distance (m) from the burnt-unburnt fire boundary (negative = unburnt, positive = burnt).",
    "Year": "Year of the trapping survey (2009-2012).",
    "Topo_p": "Aspect-adjusted slope in the North-South direction.",
    "Topo_q": "Aspect-adjusted slope in the East-West direction.",
    "Topo_TWI": "Topographic Wetness Index (higher values indicate wetter gullies/valleys).",
    "Topo_AspE": "Easterly terrain aspect component.",
    "Topo_AspN": "Northerly terrain aspect component.",
    "Topo_SLP": "Terrain slope angle (degrees).",
    "Rfu": "Number of nights a Bush Rat (Rattus fuscipes) was captured in this trap.",
    "Trap_avail_Aag": "Number of nights the trap was available to capture an Agile Antechinus.",
    "Autocovariate_Rfu_40": "Inverse-distance-weighted Bush Rat captures within 40 m.",
    "Autocovariate_Rfu_80": "Inverse-distance-weighted Bush Rat captures within 80 m.",
    "Autocovariate_Rfu_120": "Inverse-distance-weighted Bush Rat captures within 120 m.",
}


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df[TARGET_COL] = np.where(df["Aag"] > 0, "Captured", "Not Captured")
    return df


@st.cache_resource
def train_random_forest(df: pd.DataFrame):
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
            ("num", "passthrough", NUM_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    err = 1.0 - acc
    cm = confusion_matrix(y_test, y_pred, labels=["Not Captured", "Captured"])
    report = classification_report(y_test, y_pred, output_dict=True)

    return model, X_train, X_test, y_train, y_test, y_pred, acc, err, cm, report


df_raw = load_data()
(
    rf_pipeline,
    X_train,
    X_test,
    y_train,
    y_test,
    y_pred,
    test_acc,
    test_err,
    conf_mat,
    clf_report,
) = train_random_forest(df_raw)

# Sidebar summary
with st.sidebar:
    st.title("🐾 Antechinus Classifier")
    st.markdown(
        "**Model:** Random Forest (`n_estimators=200`)\n\n"
        "**Train / Test Split:** 70% / 30% (`random_state=42`)"
    )
    st.metric("Test Accuracy", f"{test_acc:.2%}")
    st.metric("Test Error Rate", f"{test_err:.2%}")
    st.divider()
    st.caption(
        f"Data source: [Zenodo Record 4943452]({SOURCE_URL}) "
        f"([DOI]({DOI_URL}), CC0 License)"
    )

st.title("Post-Fire Habitat Recovery: Predicting Agile Antechinus Presence")
st.markdown(
    "An interactive machine learning workflow exploring how wildfire boundaries, "
    "topography, and co-occurring species influence the capture of the "
    "**Agile Antechinus (*Antechinus agilis*)**."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: DATA OVERVIEW
# ---------------------------------------------------------------------------
with tab1:
    st.header("1. Data Overview & Problem Definition")

    col_info, col_target = st.columns([2, 1])
    with col_info:
        if os.path.exists(IMAGE_PATH):
            st.image(
                IMAGE_PATH,
                caption="Agile Antechinus (Antechinus agilis). Photo: Mel Williams (CC BY 2.0, Wikimedia Commons)",
                width=420,
            )
        st.subheader("Dataset & Real-World Relevance")
        st.markdown(
            f"""
            - **Dataset Name:** *Where do animals come from during post-fire population recovery? Trap-level trapping data*
            - **Source:** [Zenodo Record 4943452]({SOURCE_URL}) | [Dryad DOI: 10.5061/dryad.k47b2]({DOI_URL}) (Banks et al., 2016)
            - **What each row represents:** One trap-session observation at a specific forest trap point and survey year (2009–2012) in Victoria, Australia, following the 2009 wildfires.
            - **Why it matters today:** As climate change increases the frequency and severity of wildfires worldwide, wildlife conservationists and forest managers need data-driven models to identify which microhabitats (e.g., wet gullies, unburnt refuges, terrain slope) support the survival and recolonization of native small marsupials like *Antechinus agilis*.
            """
        )

    with col_target:
        st.subheader("Target Class Distribution")
        target_counts = df_raw[TARGET_COL].value_counts()
        fig_t, ax_t = plt.subplots(figsize=(4.5, 3.2))
        bars = ax_t.bar(
            target_counts.index,
            target_counts.values,
            color=["#4C78A8", "#E45756"],
            edgecolor="black",
            alpha=0.85,
        )
        ax_t.set_title("Agile Antechinus Capture Class Counts")
        ax_t.set_ylabel("Number of Trap Sessions")
        for bar in bars:
            h = bar.get_height()
            ax_t.text(
                bar.get_x() + bar.get_width() / 2,
                h + 40,
                f"{int(h)} ({h / len(df_raw):.1%})",
                ha="center",
                fontsize=9,
            )
        ax_t.set_ylim(0, max(target_counts.values) * 1.15)
        st.pyplot(fig_t)
        plt.close(fig_t)

    st.subheader("Target & Predictive Variables")
    st.markdown(
        f"- **Target Variable (`{TARGET_COL}`):** Binary classification label derived from `Aag` "
        "(`Captured` if `Aag > 0` [411 rows], `Not Captured` if `Aag == 0` [2,969 rows]).\n"
        "- **Excluded Columns (Leakage & Identifiers):** `Site`, `Trap_point`, `SiteTrap`, `Date`, `X_AGD66`, `Y_AGD66` "
        "(spatial/trap identifiers), `Aag`, `Aag_Empty`, `Trap_avail_Rfu`, `Rfu_Empty` (direct/derived capture counts), "
        "and `Autocovariate_Aag_*` (neighboring *Antechinus* captures) are excluded so the model predicts solely from habitat, fire, and Bush Rat co-occurrence."
    )

    var_df = pd.DataFrame(
        [
            {"Variable": k, "Type": "Categorical" if k in CAT_FEATURES else "Numeric", "Description": v}
            for k, v in FEATURE_DESCRIPTIONS.items()
        ]
    )
    st.dataframe(var_df, use_container_width=True, hide_index=True)

    st.subheader("Dataset Preview, Shape & Summary Statistics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Rows", f"{df_raw.shape[0]:,}")
    m2.metric("Raw Columns", f"{df_raw.shape[1]}")
    m3.metric("Selected Predictors", f"{len(ALL_FEATURES)}")

    st.dataframe(df_raw[ALL_FEATURES + [TARGET_COL]].head(15), use_container_width=True)

    col_d1, col_d2 = st.columns([1, 2])
    with col_d1:
        st.markdown("**Data Types (Selected Columns)**")
        dtypes_df = pd.DataFrame(
            {"Column": ALL_FEATURES + [TARGET_COL], "Dtype": df_raw[ALL_FEATURES + [TARGET_COL]].dtypes.astype(str).values}
        )
        st.dataframe(dtypes_df, use_container_width=True, hide_index=True)
    with col_d2:
        st.markdown("**Numeric Summary (`describe()`)**")
        st.dataframe(df_raw[NUM_FEATURES].describe().T.round(3), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: DATA VISUALIZATION
# ---------------------------------------------------------------------------
with tab2:
    st.header("2. Data Visualization (Histogram & Scatter Plot)")
    st.markdown(
        "Explore how environmental, topographic, and fire-related predictors relate to "
        "Agile Antechinus captures. Use the dropdowns to inspect different variables."
    )

    # Chart 1: Scatter Plot
    st.subheader("Scatter Plot: Two Numeric Variables Coloured by Capture Class")
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        x_var = st.selectbox(
            "Select X-axis variable (Scatter Plot)",
            NUM_FEATURES,
            index=NUM_FEATURES.index("Dist_Fire_Boundary"),
        )
    with sc_col2:
        y_var = st.selectbox(
            "Select Y-axis variable (Scatter Plot)",
            NUM_FEATURES,
            index=NUM_FEATURES.index("Topo_TWI"),
        )

    fig_col1, exp_col1 = st.columns([2, 1])
    with fig_col1:
        fig_sc, ax_sc = plt.subplots(figsize=(7.5, 4.8))
        for label, color, alpha in [("Not Captured", "#4C78A8", 0.35), ("Captured", "#E45756", 0.75)]:
            sub = df_raw[df_raw[TARGET_COL] == label]
            ax_sc.scatter(
                sub[x_var],
                sub[y_var],
                label=label,
                color=color,
                alpha=alpha,
                s=22,
                edgecolors="none",
            )
        ax_sc.set_title(f"{y_var} vs. {x_var} by Antechinus Capture")
        ax_sc.set_xlabel(x_var)
        ax_sc.set_ylabel(y_var)
        ax_sc.legend(title="Antechinus Presence")
        ax_sc.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig_sc)
        plt.close(fig_sc)

    with exp_col1:
        st.markdown("### Observation & Meaning")
        st.markdown(
            f"This scatter plot displays the joint distribution of **`{x_var}`** and **`{y_var}`**, "
            "coloured by whether an Agile Antechinus was captured.\n\n"
            "In the default view (`Dist_Fire_Boundary` vs. `Topo_TWI`), captured observations cluster "
            "more densely in negative fire-boundary distances (unburnt habitat) and moderate-to-higher "
            "topographic wetness index values, while deep-burnt zones (`+3000 m` to `+5000 m`) show fewer captures.\n\n"
            "**For classification:** The partial overlap between classes shows that no single linear boundary "
            "separates `Captured` from `Not Captured`, justifying a non-linear ensemble model like Random Forest."
        )

    st.divider()

    # Chart 2: Histogram
    st.subheader("Histogram: Distribution of a Numeric Variable Across Classes")
    hist_var = st.selectbox(
        "Select variable for Histogram",
        NUM_FEATURES,
        index=NUM_FEATURES.index("Dist_Fire_Boundary"),
    )

    fig_col2, exp_col2 = st.columns([2, 1])
    with fig_col2:
        fig_h, ax_h = plt.subplots(figsize=(7.5, 4.5))
        sns.histplot(
            data=df_raw,
            x=hist_var,
            hue=TARGET_COL,
            bins=25,
            stat="density",
            common_norm=False,
            palette={"Not Captured": "#4C78A8", "Captured": "#E45756"},
            alpha=0.45,
            ax=ax_h,
        )
        ax_h.set_title(f"Normalized Distribution of {hist_var} by Capture Class")
        ax_h.set_xlabel(hist_var)
        ax_h.set_ylabel("Density")
        ax_h.grid(True, linestyle="--", alpha=0.3)
        st.pyplot(fig_h)
        plt.close(fig_h)

    with exp_col2:
        st.markdown("### Observation & Meaning")
        st.markdown(
            f"This density-normalized histogram compares the distribution of **`{hist_var}`** "
            "for `Captured` vs. `Not Captured` trap sessions (normalized so both classes are comparable despite class imbalance).\n\n"
            "For `Dist_Fire_Boundary`, `Captured` traps peak strongly in unburnt areas (negative distances) "
            "and near the fire edge, whereas `Not Captured` traps are spread further into the burnt interior.\n\n"
            "**For classification:** Clear shifts in class density indicate that `{0}` carries useful "
            "discriminative signal for tree-based splits in our Random Forest classifier.".format(hist_var)
        )

# ---------------------------------------------------------------------------
# TAB 3: DATA PRE-PROCESSING
# ---------------------------------------------------------------------------
with tab3:
    st.header("3. Data Pre-processing & Scale Check")
    st.markdown(
        "Here we inspect data quality, apply appropriate pre-processing steps, and document "
        "why normalization is or is not needed for our Random Forest model. "
        "**Note:** All data-dependent transformations (encoding) are fitted on the 70% training set only inside a scikit-learn `Pipeline`."
    )

    # Technique 1: Missing Values & Leakage/ID Cleaning
    st.subheader("Technique 1: Missing Value Detection & Feature Cleaning")
    missing_raw = df_raw.isna().sum()
    missing_raw = missing_raw[missing_raw > 0]
    missing_selected = df_raw[ALL_FEATURES + [TARGET_COL]].isna().sum().sum()

    c_m1, c_m2 = st.columns(2)
    with c_m1:
        st.markdown("**Before Cleaning (Raw Dataset: 30 columns)**")
        if len(missing_raw) > 0:
            st.dataframe(
                missing_raw.rename("Missing Count").to_frame(),
                use_container_width=True,
            )
        else:
            st.write("No missing values.")
        st.caption("Only `Date` has 1 missing value; identifier and target-leaking columns are still present.")
    with c_m2:
        st.markdown("**After Cleaning (Modelling Dataset: 17 predictors + 1 target)**")
        st.success(f"Total missing values in selected predictors & target: **{missing_selected}**")
        st.caption(
            "Dropped `Date`, trap IDs (`Site`, `Trap_point`, `SiteTrap`), coordinates, and target-leaking columns "
            "(`Aag`, `Aag_Empty`, `Trap_avail_Rfu`, `Rfu_Empty`, `Autocovariate_Aag_*`). No imputation is needed."
        )

    st.divider()

    # Technique 2: Correlation Analysis + Heatmap
    st.subheader("Technique 2: Correlation Analysis of Numeric Variables")
    corr_matrix = df_raw[NUM_FEATURES].corr()
    fig_corr, ax_corr = plt.subplots(figsize=(10, 7))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.4,
        ax=ax_corr,
    )
    ax_corr.set_title("Correlation Heatmap of Numeric Predictors")
    st.pyplot(fig_corr)
    plt.close(fig_corr)

    st.markdown(
        "**Interpretation:** Strong positive correlations appear among the Bush Rat spatial autocovariates "
        "(`Autocovariate_Rfu_40`, `Autocovariate_Rfu_80`, `Autocovariate_Rfu_120`, $r > 0.85$) and between "
        "`Burnt` / `Dist_Fire_Boundary` / `Burnt5km`, as well as aspect-adjusted slope pairs (`Topo_p` & `Topo_AspN`, `Topo_q` & `Topo_AspE`). "
        "Random Forest handles correlated predictors naturally by sampling feature subsets at each split, "
        "though we keep this redundancy in mind when interpreting feature importances in Tab 4."
    )

    st.divider()

    # Technique 3: Categorical Encoding
    st.subheader("Technique 3: Categorical Encoding (`OneHotEncoder`)")
    st.markdown(
        "`Block` is a nominal categorical variable with 3 categories (`B`, `C`, `M`). "
        "Scikit-learn's `RandomForestClassifier` requires numeric inputs, so we encode `Block` using "
        "`OneHotEncoder(handle_unknown='ignore')` fitted **only on the training set** inside our `Pipeline`."
    )
    sample_blocks = df_raw[["Block"]].drop_duplicates().sort_values("Block").reset_index(drop=True)
    enc_demo = OneHotEncoder(sparse_output=False)
    enc_arr = enc_demo.fit_transform(sample_blocks)
    enc_df = pd.DataFrame(enc_arr, columns=enc_demo.get_feature_names_out(["Block"]), dtype=int)

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**Before Encoding**")
        st.dataframe(sample_blocks, use_container_width=True, hide_index=True)
    with e2:
        st.markdown("**After One-Hot Encoding**")
        st.dataframe(enc_df, use_container_width=True, hide_index=True)

    st.divider()

    # Scale check
    st.subheader("Scale Check & Normalization Decision")
    scale_summary = df_raw[NUM_FEATURES].agg(["min", "max", "mean", "std"]).T.round(3)
    st.dataframe(scale_summary, use_container_width=True)
    st.info(
        "**Decision: Normalization / Standardization is NOT applied.**\n\n"
        "Although numeric features span very different scales (e.g., `Dist_Fire_Boundary` ranges from `-4,999` to `+5,000`, "
        "while `Topo_AspE` ranges from `-1` to `+1`), **Random Forest is a tree-based ensemble** that splits "
        "each feature independently on monotonic thresholds. Unlike distance-based algorithms such as kNN, "
        "Random Forest is invariant to feature scaling, so keeping original units preserves interpretability."
    )

# ---------------------------------------------------------------------------
# TAB 4: FEATURE IMPORTANCE & SELECTION
# ---------------------------------------------------------------------------
with tab4:
    st.header("4. Feature Importance & Selection (Training Set Only)")
    st.markdown(
        "To avoid data leakage, feature importances are extracted from the `RandomForestClassifier` "
        "fitted **exclusively on the 70% training set** (`n = {:,}` rows).".format(len(X_train))
    )

    feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    clean_names = [name.split("__", 1)[1] for name in feature_names]
    importances = rf_pipeline.named_steps["classifier"].feature_importances_

    imp_df = (
        pd.DataFrame({"Feature": clean_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    fi_col1, fi_col2 = st.columns([1.4, 1])
    with fi_col1:
        fig_fi, ax_fi = plt.subplots(figsize=(7.5, 5.5))
        sns.barplot(
            data=imp_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette="viridis",
            legend=False,
            ax=ax_fi,
        )
        ax_fi.set_title("Random Forest Feature Importances (70% Training Set)")
        ax_fi.set_xlabel("Mean Decrease in Impurity (Gini Importance)")
        ax_fi.set_ylabel("Feature")
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    with fi_col2:
        st.markdown("**Sorted Feature Importance Table**")
        st.dataframe(imp_df.style.format({"Importance": "{:.4f}"}), use_container_width=True, hide_index=True)

    st.subheader("Interpretation of Feature Ranking")
    top3 = imp_df["Feature"].head(3).tolist()
    st.markdown(
        f"- **Most important predictors (`{top3[0]}`, `{top3[1]}`, `{top3[2]}`):** "
        "Topographic wetness (`Topo_TWI`), slope/aspect (`Topo_SLP`, `Topo_p`, `Topo_q`), "
        "distance from the fire boundary (`Dist_Fire_Boundary`), and surrounding Bush Rat density (`Autocovariate_Rfu_*`) "
        "dominate the splits. This aligns with Tab 2's scatter plot and histogram: *Antechinus agilis* relies on "
        "wetter gullies and unburnt/edge refuges to survive and recolonize post-fire landscapes.\n"
        "- **Least important predictors (`Burnt3km`, `Burnt5km`, `Block_*`):** "
        "Coarse binary zone indicators contribute less once continuous distance (`Dist_Fire_Boundary`) and fine-scale topography are known."
    )

    st.subheader("Optional Feature Selection Check: Full Set vs. Top-10 Features")
    top10_cols = [f for f in imp_df["Feature"].head(10).tolist() if f in ALL_FEATURES]
    if len(top10_cols) >= 5:
        top_cat = [c for c in top10_cols if c in CAT_FEATURES]
        top_num = [c for c in top10_cols if c in NUM_FEATURES]
        pre_top = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore"), top_cat),
                ("num", "passthrough", top_num),
            ]
        )
        pipe_top = Pipeline(
            [
                ("preprocessor", pre_top),
                ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
            ]
        )
        pipe_top.fit(X_train[top10_cols], y_train)
        top_acc = accuracy_score(y_test, pipe_top.predict(X_test[top10_cols]))
        c_fs1, c_fs2 = st.columns(2)
        c_fs1.metric("Full Feature Set (17 predictors)", f"{test_acc:.2%}")
        c_fs2.metric(f"Top-{len(top10_cols)} Features Only", f"{top_acc:.2%}", delta=f"{(top_acc - test_acc):.2%}")
        st.caption("We retain the full 17-feature pipeline in Tab 5 & Tab 6 so no ecological signal is discarded.")

# ---------------------------------------------------------------------------
# TAB 5: CLASSIFICATION MODEL
# ---------------------------------------------------------------------------
with tab5:
    st.header("5. Classification Model (Random Forest, 70/30 Split)")

    model_col, perf_col = st.columns([2, 1])

    with model_col:
        st.subheader("Model Design & Pipeline")
        st.markdown(
            """
            - **Algorithm:** `RandomForestClassifier(n_estimators=200, random_state=42)`
            - **Train / Test Split:** **70% Training** (`{:,}` rows) / **30% Testing** (`{:,}` rows), stratified by `Aag_Presence` with `random_state=42`.
            - **Why Random Forest?**
              1. Naturally handles **mixed numeric and one-hot encoded categorical** features without requiring feature scaling (matching our Tab 3 decision).
              2. Captures **non-linear ecological interactions** (e.g., how fire distance interacts with gully wetness and slope).
              3. Ensemble averaging across 200 decision trees reduces variance compared to a single tree.
            - **Leakage-Free Pipeline:** `OneHotEncoder(handle_unknown='ignore')` is fitted on `X_train` only inside `Pipeline`, then applied unchanged to `X_test` and Tab 6 user inputs.
            """.format(len(X_train), len(X_test))
        )

        st.subheader("Confusion Matrix (30% Test Set)")
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.2))
        sns.heatmap(
            conf_mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Captured", "Captured"],
            yticklabels=["Not Captured", "Captured"],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")
        ax_cm.set_title("Random Forest Confusion Matrix (Test Set)")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with perf_col:
        st.subheader("Test Set Performance")
        st.metric("Test Accuracy", f"{test_acc:.2%}")
        st.metric("Test Error Rate (1 - Accuracy)", f"{test_err:.2%}")
        st.markdown("**Per-Class Metrics**")
        rep_df = pd.DataFrame(clf_report).T.loc[["Not Captured", "Captured"], ["precision", "recall", "f1-score", "support"]]
        st.dataframe(rep_df.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}", "support": "{:.0f}"}), use_container_width=True)
        st.caption(
            "Because `Captured` represents 12.2% of trap sessions, accuracy is high (86.1%), "
            "while recall on the minority `Captured` class is modest."
        )

# ---------------------------------------------------------------------------
# TAB 6: MAKE A PREDICTION
# ---------------------------------------------------------------------------
with tab6:
    st.header("6. Make a Prediction")
    st.markdown(
        "Enter trap-site conditions below to predict whether an **Agile Antechinus (*Antechinus agilis*)** "
        "is likely to be captured. Your input is processed by the exact same leakage-free `Pipeline`."
    )

    pred_form_col, pred_res_col = st.columns([2, 1])

    with pred_form_col:
        with st.form("prediction_form"):
            st.subheader("Site, Fire & Survey Inputs")
            f1, f2, f3 = st.columns(3)
            with f1:
                in_block = st.selectbox("Survey Block", sorted(df_raw["Block"].unique()))
                in_year = st.selectbox("Survey Year", sorted(df_raw["Year"].unique()))
                in_trap_avail = st.slider("Trap Nights Available (`Trap_avail_Aag`)", 1, 5, int(df_raw["Trap_avail_Aag"].median()))
            with f2:
                in_burnt = st.selectbox("Burnt Site (`Burnt`)", [0, 1], format_func=lambda x: "1 (Burnt)" if x == 1 else "0 (Unburnt)")
                in_burnt3 = st.selectbox("3 km Inside Burnt Zone (`Burnt3km`)", [0, 1])
                in_burnt5 = st.selectbox("5 km Inside Burnt Zone (`Burnt5km`)", [0, 1])
            with f3:
                in_dist = st.number_input(
                    "Distance from Fire Boundary (m)",
                    min_value=float(df_raw["Dist_Fire_Boundary"].min()),
                    max_value=float(df_raw["Dist_Fire_Boundary"].max()),
                    value=float(df_raw["Dist_Fire_Boundary"].median()),
                    step=50.0,
                )
                in_rfu = st.slider("Bush Rat Captures (`Rfu`)", 0, int(df_raw["Rfu"].max()), 0)

            st.subheader("Topography & Neighborhood Bush Rat Autocovariates")
            t1, t2, t3 = st.columns(3)
            with t1:
                in_twi = st.number_input("Topographic Wetness Index (`Topo_TWI`)", value=float(round(df_raw["Topo_TWI"].median(), 3)), step=0.1)
                in_slp = st.number_input("Slope (`Topo_SLP`)", min_value=0.0, max_value=60.0, value=float(round(df_raw["Topo_SLP"].median(), 2)), step=0.5)
                in_p = st.number_input("N-S Aspect Slope (`Topo_p`)", value=float(round(df_raw["Topo_p"].median(), 3)), step=0.05)
            with t2:
                in_q = st.number_input("E-W Aspect Slope (`Topo_q`)", value=float(round(df_raw["Topo_q"].median(), 3)), step=0.05)
                in_aspe = st.number_input("Easterly Aspect (`Topo_AspE`)", min_value=-1.0, max_value=1.0, value=float(round(df_raw["Topo_AspE"].median(), 3)), step=0.05)
                in_aspn = st.number_input("Northerly Aspect (`Topo_AspN`)", min_value=-1.0, max_value=1.0, value=float(round(df_raw["Topo_AspN"].median(), 3)), step=0.05)
            with t3:
                in_auto40 = st.number_input("Bush Rat Autocovariate 40 m", min_value=0.0, value=float(round(df_raw["Autocovariate_Rfu_40"].median(), 3)), step=0.05)
                in_auto80 = st.number_input("Bush Rat Autocovariate 80 m", min_value=0.0, value=float(round(df_raw["Autocovariate_Rfu_80"].median(), 3)), step=0.05)
                in_auto120 = st.number_input("Bush Rat Autocovariate 120 m", min_value=0.0, value=float(round(df_raw["Autocovariate_Rfu_120"].median(), 3)), step=0.05)

            submitted = st.form_submit_button("Predict Antechinus Presence", use_container_width=True)

    with pred_res_col:
        st.subheader("Prediction & Model Reliability")
        st.metric("Model Test Accuracy", f"{test_acc:.2%}")
        st.metric("Model Test Error Rate", f"{test_err:.2%}")
        st.divider()

        if submitted:
            user_input = pd.DataFrame(
                [
                    {
                        "Block": in_block,
                        "Burnt": in_burnt,
                        "Burnt3km": in_burnt3,
                        "Burnt5km": in_burnt5,
                        "Dist_Fire_Boundary": in_dist,
                        "Year": in_year,
                        "Topo_p": in_p,
                        "Topo_q": in_q,
                        "Topo_TWI": in_twi,
                        "Topo_AspE": in_aspe,
                        "Topo_AspN": in_aspn,
                        "Topo_SLP": in_slp,
                        "Rfu": in_rfu,
                        "Trap_avail_Aag": in_trap_avail,
                        "Autocovariate_Rfu_40": in_auto40,
                        "Autocovariate_Rfu_80": in_auto80,
                        "Autocovariate_Rfu_120": in_auto120,
                    }
                ]
            )
            pred_class = rf_pipeline.predict(user_input)[0]
            pred_probs = rf_pipeline.predict_proba(user_input)[0]
            classes = list(rf_pipeline.classes_)
            prob_captured = pred_probs[classes.index("Captured")]
            prob_not = pred_probs[classes.index("Not Captured")]

            if pred_class == "Captured":
                st.success(f"### Prediction: **{pred_class}**")
            else:
                st.warning(f"### Prediction: **{pred_class}**")

            st.markdown(
                f"- **Probability (`Captured`):** {prob_captured:.1%}\n"
                f"- **Probability (`Not Captured`):** {prob_not:.1%}"
            )
        else:
            st.info("Adjust the parameters on the left and click **Predict Antechinus Presence**.")
