
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).parent

st.set_page_config(
    page_title="ChurnAI | Customer Intelligence",
    page_icon="🧠",
    layout="wide"
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

.stApp {
    background: #f6f8fc;
    color: #172033;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    padding-top: 2rem;
    max-width: 1440px;
}

[data-testid="stSidebar"] {
    background: #101a32;
}

[data-testid="stSidebar"] * {
    color: #e8edff !important;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    letter-spacing: -.03em;
}

.hero {
    background: linear-gradient(
        115deg,
        #14213f,
        #253b79 58%,
        #4969f5
    );
    border-radius: 22px;
    padding: 30px 34px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white !important;
    font-size: 2.15rem;
}

.hero p {
    color: #dce5ff;
    margin: 0;
}

.eyebrow {
    color: #a9bcff;
    letter-spacing: .13em;
    font-size: .72rem;
    font-weight: 700;
}

.metric-card, .panel {
    background: white;
    border: 1px solid #e9edf5;
    border-radius: 17px;
    padding: 19px 21px;
    box-shadow: 0 5px 18px #192a5009;
    margin-bottom: 14px;
}

.metric-label {
    color: #78849b;
    font-size: .8rem;
    font-weight: 700;
}

.metric-value {
    color: #17233e;
    font-size: 1.8rem;
    font-weight: 800;
}

.metric-note, .muted {
    color: #8792a8;
    font-size: .8rem;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(100deg, #4565f5, #6a7df8);
    border: 0;
    border-radius: 11px;
    min-height: 2.8rem;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e9edf5;
    padding: 14px;
    border-radius: 14px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD MODEL AND PREPROCESSING OBJECTS
# ============================================================

@st.cache_resource
def load_assets():

    asset_path = ROOT / "customer_churn_app_assets.pkl"

    with open(asset_path, "rb") as f:
        assets = pickle.load(f)

    # Recreate the original ANN architecture.
    # Input features = 12
    # Hidden layer 1 = 64 neurons
    # Hidden layer 2 = 32 neurons
    # Output layer = 1 neuron

    model = Sequential([
        Input(shape=(12,)),
        Dense(64, activation="relu"),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    # Load already-trained weights.
    # This does NOT train the model again.

    model.set_weights(assets["model_weights"])

    scaler = assets["scaler"]
    gender_enc = assets["label_encoder_gender"]
    geo_enc = assets["onehot_encoder_geo"]

    return model, scaler, gender_enc, geo_enc


@st.cache_data
def load_data():

    return pd.read_csv(ROOT / "Churn_Modelling.csv")


# Load project files safely.

try:

    model, scaler, gender_enc, geo_enc = load_assets()

    data = load_data()

except Exception as e:

    st.error(
        "Could not load project files. "
        "Keep app.py, the pickle bundle and CSV together."
    )

    st.exception(e)

    st.stop()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def metric(label, value, note):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 5. DATA PREPROCESSING
# ============================================================

def prepare(raw):

    required_columns = [
        "CreditScore",
        "Geography",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in raw.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing columns: " + ", ".join(missing_columns)
        )

    x = raw[required_columns].copy()

    # Encode Gender using the saved LabelEncoder.

    x["Gender"] = gender_enc.transform(
        x["Gender"].astype(str)
    )

    # Encode Geography using the saved OneHotEncoder.

    geo_encoded = geo_enc.transform(
        x[["Geography"]]
    )

    # Support both sparse and dense encoder outputs.

    if hasattr(geo_encoded, "toarray"):
        geo_encoded = geo_encoded.toarray()

    geo_columns = geo_enc.get_feature_names_out(
        ["Geography"]
    )

    geo_df = pd.DataFrame(
        geo_encoded,
        columns=geo_columns,
        index=x.index
    )

    x = pd.concat(
        [x.drop(columns=["Geography"]), geo_df],
        axis=1
    )

    # Maintain exactly the feature order used during training.

    feature_order = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "Geography_France",
        "Geography_Germany",
        "Geography_Spain"
    ]

    return x[feature_order]


# ============================================================
# 6. PREDICTION FUNCTION
# ============================================================

def predict(raw):

    processed_data = prepare(raw)

    scaled_data = scaler.transform(processed_data)

    # Direct inference through the already-built ANN.
    # No additional model building takes place here.

    predictions = model(
        scaled_data,
        training=False
    )

    return np.asarray(predictions).reshape(-1)


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.markdown("## 🧠 ChurnAI")

    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Predict Churn",
            "Dataset Analytics",
            "Model Insights",
            "About"
        ]
    )

    st.markdown("---")

    st.success("ANN model loaded")

    st.caption("TensorFlow · Keras · StandardScaler")


# ============================================================
# 8. OVERVIEW PAGE
# ============================================================

if page == "Overview":

   
    st.markdown(
    '<div class="hero">'
    '<div class="eyebrow">CUSTOMER RETENTION INTELLIGENCE</div>'
    '<h1>Know who may leave.<br>Act before they do.</h1>'
    '<p>Estimate customer churn probability with your trained Artificial Neural Network.</p>'
    '</div>',
    unsafe_allow_html=True
   )


    total = len(data)

    churn = int(data["Exited"].sum())

    stayed = total - churn

    a, b, c, d = st.columns(4)

    with a:
        metric(
            "CUSTOMERS IN DATASET",
            f"{total:,}",
            "Rows in supplied dataset"
        )

    with b:
        metric(
            "HISTORICAL CHURN",
            f"{churn:,}",
            "Customers labelled exited"
        )

    with c:
        metric(
            "RETAINED CUSTOMERS",
            f"{stayed:,}",
            "Customers labelled retained"
        )

    with d:
        metric(
            "HISTORICAL CHURN RATE",
            f"{churn / total:.1%}",
            "Dataset proportion, not model accuracy"
        )

    left, right = st.columns(2)

    with left:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        st.subheader("Churn distribution")

        q = (
            data["Exited"]
            .map({0: "Stayed", 1: "Exited"})
            .value_counts()
            .rename_axis("Outcome")
            .reset_index(name="Customers")
        )

        fig = px.pie(
            q,
            names="Outcome",
            values="Customers",
            hole=0.68,
            color="Outcome",
            color_discrete_map={
                "Stayed": "#4969f5",
                "Exited": "#f28a73"
            }
        )

        fig.update_layout(
            height=320,
            margin=dict(t=10, b=10),
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        st.subheader("Churn by geography")

        q = data.groupby(
            "Geography",
            as_index=False
        )["Exited"].mean()

        q["Churn rate (%)"] = q["Exited"] * 100

        fig = px.bar(
            q,
            x="Geography",
            y="Churn rate (%)",
            text_auto=".1f",
            color="Geography",
            color_discrete_sequence=[
                "#4969f5",
                "#7b8df7",
                "#a9b4fb"
            ]
        )

        fig.update_layout(
            showlegend=False,
            height=320,
            margin=dict(t=10, b=10),
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.markdown("</div>", unsafe_allow_html=True)

    st.info(
        "Use Predict Churn to score an individual customer "
        "or upload a CSV for batch scoring."
    )


# ============================================================
# 9. PREDICT CHURN PAGE
# ============================================================

elif page == "Predict Churn":

    st.title("Customer churn prediction")

    st.markdown(
        '<p class="muted">Your notebook preprocessing is '
        'applied before the ANN inference.</p>',
        unsafe_allow_html=True
    )

    if "history" not in st.session_state:
        st.session_state.history = []

    with st.form("prediction"):

        st.markdown(
            '<div class="panel">',
            unsafe_allow_html=True
        )

        st.subheader("Customer profile")

        a, b, c = st.columns(3)

        with a:

            credit = st.number_input(
                "Credit score",
                300,
                900,
                650
            )

            geo = st.selectbox(
                "Geography",
                ["France", "Germany", "Spain"]
            )

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"]
            )

            age = st.number_input(
                "Age",
                18,
                100,
                35
            )

        with b:

            tenure = st.number_input(
                "Tenure (years)",
                0,
                10,
                5
            )

            balance = st.number_input(
                "Account balance",
                min_value=0.0,
                value=65000.0,
                step=1000.0
            )

            products = st.selectbox(
                "Number of products",
                [1, 2, 3, 4],
                index=1
            )

        with c:

            card = st.selectbox(
                "Has credit card?",
                ["Yes", "No"]
            )

            active = st.selectbox(
                "Active member?",
                ["Yes", "No"]
            )

            salary = st.number_input(
                "Estimated salary",
                min_value=0.0,
                value=75000.0,
                step=1000.0
            )

        st.markdown("</div>", unsafe_allow_html=True)

        predict_button = st.form_submit_button(
            "✦ Predict churn probability",
            type="primary",
            use_container_width=True
        )

    if predict_button:

        customer = pd.DataFrame([
            {
                "CreditScore": credit,
                "Geography": geo,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": products,
                "HasCrCard": int(card == "Yes"),
                "IsActiveMember": int(active == "Yes"),
                "EstimatedSalary": salary
            }
        ])

        try:

            probability = float(
                predict(customer)[0]
            )

            prediction_class = int(probability > 0.5)

            st.session_state.last = {
                "p": probability,
                "cls": prediction_class
            }

            st.session_state.history.insert(
                0,
                {
                    "Time": pd.Timestamp.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Age": age,
                    "Geography": geo,
                    "Probability": probability,
                    "Prediction": (
                        "Likely to churn"
                        if prediction_class
                        else "Likely to stay"
                    )
                }
            )

        except Exception as e:

            st.error("Prediction failed.")

            st.exception(e)

    # Display prediction result.

    if "last" in st.session_state:

        probability = st.session_state.last["p"]

        prediction_class = st.session_state.last["cls"]

        left, right = st.columns([1, 1.2])

        with left:

            if prediction_class:

                st.error(
                    "HIGHER CHURN RISK · Predicted Exited"
                )

            else:

                st.success(
                    "LOWER CHURN RISK · Predicted Stayed"
                )

            st.metric(
                "Estimated churn probability",
                f"{probability:.2%}"
            )

            st.caption(
                "Estimate only, not a guarantee of customer behaviour."
            )

        with right:

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%"},
                    title={"text": "CHURN PROBABILITY"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {
                            "color": (
                                "#f28a73"
                                if prediction_class
                                else "#4969f5"
                            )
                        },
                        "steps": [
                            {
                                "range": [0, 50],
                                "color": "#e8edff"
                            },
                            {
                                "range": [50, 100],
                                "color": "#fff0eb"
                            }
                        ],
                        "threshold": {
                            "line": {
                                "color": "#17233e",
                                "width": 3
                            },
                            "value": 50
                        }
                    }
                )
            )

            fig.update_layout(
                height=260,
                margin=dict(t=40, b=5),
                paper_bgcolor="white"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    # ========================================================
    # BATCH PREDICTION
    # ========================================================

    st.markdown("---")

    st.subheader("Batch scoring · optional")

    st.caption(
        "CSV must contain the 10 raw customer input columns. "
        "Download the template first."
    )

    template = pd.DataFrame([
        {
            "CreditScore": 650,
            "Geography": "France",
            "Gender": "Female",
            "Age": 35,
            "Tenure": 5,
            "Balance": 65000,
            "NumOfProducts": 2,
            "HasCrCard": 1,
            "IsActiveMember": 1,
            "EstimatedSalary": 75000
        }
    ])

    st.download_button(
        "Download CSV template",
        template.to_csv(index=False).encode(),
        "churn_template.csv",
        "text/csv"
    )

    upload = st.file_uploader(
        "Upload customer CSV",
        type=["csv"]
    )

    if upload:

        try:

            batch = pd.read_csv(upload)

            probabilities = predict(batch)

            output = batch.copy()

            output["ChurnProbability"] = probabilities

            output["PredictedExited"] = (
                probabilities > 0.5
            ).astype(int)

            output["Prediction"] = np.where(
                output["PredictedExited"] == 1,
                "Likely to churn",
                "Likely to stay"
            )

            st.dataframe(
                output.head(100),
                use_container_width=True
            )

            st.download_button(
                "Download scored customers",
                output.to_csv(index=False).encode(),
                "churn_scored_customers.csv",
                "text/csv"
            )

        except Exception as e:

            st.error(
                "CSV validation/prediction failed."
            )

            st.exception(e)

    # Recent prediction history.

    if st.session_state.history:

        st.subheader("Recent predictions · this session")

        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 10. DATASET ANALYTICS PAGE
# ============================================================

elif page == "Dataset Analytics":

    st.title("Dataset analytics")

    a, b, c = st.columns(3)

    with a:

        metric(
            "RECORDS",
            f"{len(data):,}",
            "Source dataset rows"
        )

    with b:

        metric(
            "INPUT COLUMNS",
            "10",
            "Raw customer input fields"
        )

    with c:

        metric(
            "CHURN RATE",
            f"{data['Exited'].mean():.1%}",
            "Historical target proportion"
        )

    left, right = st.columns(2)

    with left:

        age_bins = pd.cut(
            data["Age"],
            [0, 25, 35, 45, 55, 65, 120],
            labels=[
                "18–25",
                "26–35",
                "36–45",
                "46–55",
                "56–65",
                "65+"
            ]
        )

        q = (
            data.assign(AgeGroup=age_bins)
            .groupby(
                "AgeGroup",
                observed=False
            )["Exited"]
            .mean()
            .mul(100)
            .reset_index(name="Churn rate (%)")
        )

        st.subheader("Churn rate by age")

        fig = px.bar(
            q,
            x="AgeGroup",
            y="Churn rate (%)",
            color_discrete_sequence=["#4969f5"]
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        q = data.groupby(
            "IsActiveMember",
            as_index=False
        )["Exited"].mean()

        q["Membership"] = q["IsActiveMember"].map(
            {0: "Inactive", 1: "Active"}
        )

        q["Churn rate (%)"] = q["Exited"] * 100

        st.subheader("Churn by active membership")

        fig = px.bar(
            q,
            x="Membership",
            y="Churn rate (%)",
            color="Membership",
            color_discrete_map={
                "Inactive": "#f28a73",
                "Active": "#4969f5"
            },
            text_auto=".1f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Sample dataset records")

    st.dataframe(
        data.drop(
            columns=[
                "RowNumber",
                "CustomerId",
                "Surname"
            ],
            errors="ignore"
        ).head(100),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "First 100 records shown; identifier and surname fields omitted."
    )


# ============================================================
# 11. MODEL INSIGHTS PAGE
# ============================================================

elif page == "Model Insights":

    st.title("Model insights")

    st.markdown(
        '<p class="muted">Architecture and inference workflow '
        'from your training notebook.</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="panel">',
        unsafe_allow_html=True
    )

    st.subheader("ANN architecture")

    layers = [
        (
            "12",
            "Input features",
            "Encoded and scaled customer profile"
        ),
        (
            "64",
            "Dense · ReLU",
            "Hidden layer 1"
        ),
        (
            "32",
            "Dense · ReLU",
            "Hidden layer 2"
        ),
        (
            "1",
            "Dense · Sigmoid",
            "Churn probability output"
        )
    ]

    for neurons, title, description in layers:

        st.markdown(
            f"""
            <div style="
                display:flex;
                gap:16px;
                align-items:center;
                margin:9px 0;
                padding:13px;
                background:#f5f7ff;
                border-radius:12px
            ">
                <b style="
                    background:#e5ebff;
                    color:#3858e8;
                    padding:10px 17px;
                    border-radius:9px
                ">
                    {neurons}
                </b>

                <div>
                    <b>{title}</b>
                    <div class="muted">{description}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        st.markdown("### Training configuration")

        st.write("""
        - Optimizer: Adam
        - Learning rate: 0.001
        - Loss: Binary crossentropy
        - Metric: Accuracy
        - Maximum epochs: 100
        - Early stopping: validation loss
        - Patience: 25
        - Restore best weights: True
        """)

    with right:

        st.markdown("### Preprocessing pipeline")

        st.write("""
        1. Drop RowNumber, CustomerId and Surname.
        2. Label-encode Gender.
        3. One-hot encode Geography.
        4. Apply saved StandardScaler to 12 features.
        5. Pass scaled values to ANN.
        """)

    st.info(
        "The app loads saved weights and preprocessing objects. "
        "It does not retrain the network at startup."
    )


# ============================================================
# 12. ABOUT PAGE
# ============================================================

else:

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">PROJECT OVERVIEW</div>

            <h1>Customer Churn Prediction</h1>

            <p>
                An end-to-end ANN demonstration
                for estimating customer churn risk.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("### Problem statement")

    st.write(
        "Customer churn occurs when customers stop using "
        "a company's products or services. Identifying "
        "customers who may leave can help businesses "
        "investigate retention opportunities."
    )

    st.markdown("### Technology stack")

    st.write(
        "Python · TensorFlow/Keras · Scikit-learn · "
        "Pandas · NumPy · Streamlit · Plotly"
    )

    st.markdown("### Prediction flow")

    st.code(
        "Customer inputs → Saved encoders → StandardScaler "
        "→ Trained ANN → Sigmoid probability → 0.5 threshold"
    )

    st.warning(
        "A predicted probability is an estimate, not a guarantee "
        "or causal explanation. This academic portfolio app "
        "should not be the sole basis for business decisions."
    )
