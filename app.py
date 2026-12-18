import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="DelayLens UK", layout="wide")
st.title("DelayLens UK – Flight Punctuality Risk Predictor")
st.caption("Route-level estimates from aggregated 2025 CAA punctuality data and Open-Meteo weather data. "
           "Not a guarantee for any single flight.")


@st.cache_resource(show_spinner="Loading the models...")
def load_everything():
    bundle = joblib.load("delaylens_models.joblib")
    nn_model = keras.models.load_model("neural_network_model.keras")
    tl_model = keras.models.load_model("transfer_learning_head.keras")
    table = pd.read_csv("model_table.csv")
    # Sentence vectors were computed in the notebook, one row per unique route text
    route_vectors = np.load("route_embeddings.npy")
    route_positions = {text: position for position, text in enumerate(table["route_text"].unique())}
    results = pd.read_csv("model_results_test_set.csv", index_col=0)
    return bundle, nn_model, tl_model, route_vectors, route_positions, table, results


bundle, nn_model, tl_model, route_vectors, route_positions, table, results = load_everything()

categorical_columns = bundle["categorical_columns"]
numeric_columns = bundle["numeric_columns"]
feature_columns = bundle["feature_columns"]
hybrid_feature_columns = bundle["hybrid_feature_columns"]
embedding_columns_to_use = bundle["embedding_columns_to_use"]
thresholds = bundle["thresholds"]
best_model_name = bundle["best_model_name"]
category_encoder = bundle["category_encoder"]
numeric_scaler = bundle["numeric_scaler"]


def make_ml_matrix(data):
    category_part = bundle["one_hot_encoder"].transform(data[categorical_columns])
    number_part = numeric_scaler.transform(data[numeric_columns])
    return np.hstack([category_part, number_part])


def make_lightgbm_table(data, columns):
    lightgbm_table = data[columns].copy()
    for column in categorical_columns:
        lightgbm_table[column] = pd.Categorical(lightgbm_table[column], categories=bundle["lgb_categories"][column])
    return lightgbm_table


def make_neural_network_inputs(data):
    codes = category_encoder.transform(data[categorical_columns]).astype(int) + 1
    inputs = {column: codes[:, position:position + 1] for position, column in enumerate(categorical_columns)}
    inputs["numeric"] = numeric_scaler.transform(data[numeric_columns])
    return inputs


def add_embedding_features(data):
    codes = category_encoder.transform(data[categorical_columns]).astype(int) + 1
    result = data.copy()
    for column in embedding_columns_to_use:
        weights = nn_model.get_layer("embedding_" + column).get_weights()[0]
        column_codes = codes[:, categorical_columns.index(column)]
        vectors = pd.DataFrame(weights[column_codes], index=data.index,
                               columns=[column + "_emb_" + str(i) for i in range(weights.shape[1])])
        result = pd.concat([result, vectors], axis=1)
    return result


def predict_logistic(data):
    return bundle["logistic_model"].predict_proba(make_ml_matrix(data))[:, 1]


def predict_svm(data):
    return bundle["svm_model"].predict_proba(make_ml_matrix(data))[:, 1]


def predict_lightgbm(data):
    return bundle["lightgbm_model"].predict_proba(make_lightgbm_table(data, feature_columns))[:, 1]


def predict_neural_network(data):
    return nn_model.predict(make_neural_network_inputs(data), verbose=0).ravel()


def predict_hybrid(data):
    hybrid_table = make_lightgbm_table(add_embedding_features(data), hybrid_feature_columns)
    lightgbm_probability = bundle["hybrid_lightgbm_model"].predict_proba(hybrid_table)[:, 1]
    stacked = np.column_stack([lightgbm_probability, predict_neural_network(data)])
    return bundle["meta_learner"].predict_proba(stacked)[:, 1]


def predict_transfer(data):
    positions = data["route_text"].map(route_positions).to_numpy()
    text_vectors = route_vectors[positions].astype("float32")
    features = np.hstack([text_vectors, numeric_scaler.transform(data[numeric_columns])])
    return tl_model.predict(features, verbose=0).ravel()


predictors = {
    "Logistic Regression": predict_logistic,
    "Support Vector Machine": predict_svm,
    "LightGBM": predict_lightgbm,
    "Neural Network": predict_neural_network,
    "Transfer Learning": predict_transfer,
    "Hybrid Model": predict_hybrid,
}
model_names = list(predictors)


@st.cache_data(show_spinner="Scoring every route with the selected model...")
def score_all_routes(model_name):
    return predictors[model_name](table)


@st.cache_resource
def load_explainer():
    return shap.TreeExplainer(bundle["lightgbm_model"])

direction_names = {"A": "Arrival", "D": "Departure"}
service_names = {"S": "Scheduled", "C": "Charter"}

st.sidebar.header("Choose a route")
airport = st.sidebar.selectbox("Reporting airport", sorted(table["reporting_airport"].unique()))
airport_rows = table[table["reporting_airport"] == airport]

airline = st.sidebar.selectbox("Airline", sorted(airport_rows["airline_name"].unique()))
airline_rows = airport_rows[airport_rows["airline_name"] == airline]

destination = st.sidebar.selectbox("Destination", sorted(airline_rows["origin_destination"].unique()))
destination_rows = airline_rows[airline_rows["origin_destination"] == destination]

direction = st.sidebar.selectbox("Direction", sorted(destination_rows["arrival_departure"].unique()),
                                 format_func=direction_names.get)
direction_rows = destination_rows[destination_rows["arrival_departure"] == direction]

service = st.sidebar.selectbox("Service", sorted(direction_rows["scheduled_charter"].unique()),
                               format_func=service_names.get)
selected = direction_rows[direction_rows["scheduled_charter"] == service].iloc[[0]].reset_index(drop=True)

st.sidebar.header("Model and what-if inputs")
model_name = st.sidebar.selectbox("Model", model_names, index=model_names.index(best_model_name))
flights_in_year = st.sidebar.number_input("Matched flights in the year", min_value=10,
                                          value=int(selected["number_flights_matched"].iloc[0]), step=10)
previous_otp = st.sidebar.slider("Previous-year on-time performance (%)", 0.0, 100.0,
                                 float(np.clip(selected["previous_otp15"].iloc[0], 0, 100)))

row = selected.copy()
row["log_flights"] = np.log1p(flights_in_year)
row["previous_otp15"] = previous_otp

risk_tab, weather_tab, compare_tab, about_tab = st.tabs(["Route risk check", "Weather context", "Compare", "About"])

with risk_tab:
    probability = float(predictors[model_name](row)[0])
    threshold = thresholds[model_name]
    risk_band = pd.cut([probability], bins=[0, 0.4, 0.6, 1], labels=["Low", "Medium", "High"], include_lowest=True)[0]
    decision_text = {True: "HIGH delay risk", False: "LOW delay risk"}[probability >= threshold]
    expected_delay = float(bundle["delay_model"].predict(make_lightgbm_table(row, feature_columns))[0])

    best_probability = float(np.clip(predictors[best_model_name](row)[0], 1e-6, 1 - 1e-6))
    best_logit = np.log(best_probability / (1 - best_probability))
    calibrated_probability = float(bundle["platt_calibrator"].predict_proba([[best_logit]])[0, 1])

    st.subheader(airline + " – " + direction_names[direction] + " – " + airport + " / " + destination)
    first_column, second_column, third_column, fourth_column = st.columns(4)
    first_column.metric("Risk of poor punctuality", f"{probability * 100:.0f}%")
    second_column.metric("Risk band", str(risk_band))
    third_column.metric("Expected average delay", f"{expected_delay:.0f} min")
    fourth_column.metric("Calibrated risk (best model)", f"{calibrated_probability * 100:.0f}%")

    st.write(f"**Decision of the {model_name}:** {decision_text} (decision threshold {threshold:.2f})")
    st.info(f"Actual 2025 on-time performance of this route record in the CAA data: "
            f"{selected['otp15'].iloc[0]:.1f}% (high risk means below 70%).")

    st.subheader("All models for this route")
    all_models = pd.DataFrame({
        "model": model_names,
        "probability_of_high_risk": [float(predictors[name](row)[0]) for name in model_names],
    })
    st.dataframe(all_models.round(3), hide_index=True)

    st.subheader("Why this risk? (SHAP, LightGBM model)")
    shap_values = load_explainer().shap_values(make_lightgbm_table(row, feature_columns))
    contributions = np.asarray(shap_values).reshape(-1)[-len(feature_columns):]
    shap_table = pd.DataFrame({"feature": feature_columns, "contribution": contributions})
    top_shap = shap_table.reindex(shap_table["contribution"].abs().sort_values(ascending=False).index).head(10)
    top_shap = top_shap.sort_values("contribution")

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.barh(top_shap["feature"], top_shap["contribution"],
              color=np.where(top_shap["contribution"] > 0, "crimson", "steelblue"))
    axis.set_xlabel("Effect on the risk (right = higher risk, left = lower risk)")
    st.pyplot(figure)
    plt.close(figure)

with weather_tab:
    weather_table = bundle["weather_features"].set_index("reporting_airport")
    exposure_columns = ["strong_gust_hours", "rain_hours", "snow_hours", "freezing_hours", "fog_hours", "thunder_hours"]

    st.subheader("Weather exposure at " + airport + " in 2025 (hours)")
    comparison = pd.DataFrame({
        airport: weather_table.loc[airport, exposure_columns],
        "average of all airports": weather_table[exposure_columns].mean(),
    })
    st.bar_chart(comparison)
    st.dataframe(weather_table.loc[[airport]].T.round(1))
    st.caption("These are yearly exposure values. They describe the climate of the airport, not the weather on the "
               "day of a flight, and they are not proof of the cause of a delay. Weather data by Open-Meteo.com (CC BY 4.0).")

with compare_tab:
    scored = table.assign(predicted_risk=score_all_routes(model_name))

    st.subheader("Average predicted risk by airport (" + model_name + ")")
    airport_ranking = scored.groupby("reporting_airport")["predicted_risk"].mean().sort_values(ascending=False)
    st.bar_chart(airport_ranking)

    st.subheader("Average predicted risk by airline (" + model_name + ")")
    airline_ranking = scored.groupby("airline_name").agg(
        records=("predicted_risk", "size"), average_predicted_risk=("predicted_risk", "mean"))
    airline_ranking = airline_ranking.loc[airline_ranking["records"] >= 20].sort_values(
        "average_predicted_risk", ascending=False)
    st.dataframe(airline_ranking.round(3))
    st.caption("All routes are scored, including routes the model was trained on. Use this view to compare airports "
               "and airlines, not to judge how accurate the model is.")

with about_tab:
    st.subheader("About DelayLens UK")
    st.write("DelayLens UK predicts whether an airport, airline, destination and direction combination is at high "
             "risk of poor punctuality. A record is high risk when fewer than 70% of its flights were early or "
             "up to 15 minutes late.")

    st.subheader("Model results on the held-out test set")
    st.dataframe(results.round(3))

    st.subheader("Data sources and attributions")
    st.markdown(
        "- **Punctuality data:** UK Civil Aviation Authority, 2025 Annual Punctuality Statistics. "
        "The CAA statistics must be referenced and not sold to a third party.\n"
        "- **Weather data:** Open-Meteo.com Historical Weather API, licensed under CC BY 4.0.\n"
        "- **Airport coordinates:** public airport location data used only to request weather."
    )

    st.subheader("Limitations")
    st.markdown(
        "- The CAA data is aggregated for the year, so the app predicts route-level risk, not the delay of one flight.\n"
        "- Weather is measured at the reporting airport only, not at the other end of the route.\n"
        "- Weather features are yearly exposure values, not the weather on the day of a flight.\n"
        "- The what-if inputs change only the flight count and the previous-year on-time performance."
    )
