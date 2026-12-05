import streamlit as st
import pandas as pd
import numpy as np
import pickle
import folium
from streamlit_folium import st_folium

st.title("Global Meteorite Historical Discovery-Density Index")

# 1. Load the pre-trained spherical KDE model
@st.cache_resource
def load_model():
    with open("meteorite_kde_model.pkl", "rb") as file:
        return pickle.load(file)

kde_model = load_model()

@st.cache_data
def get_max_density():
    df = pd.read_csv("Meteorite_Landings.csv").dropna(subset=["reclat", "reclong"])
    # Exclude invalid (0, 0) placeholder coordinates to match modelTrain.py
    df = df[~((df["reclat"] == 0.0) & (df["reclong"] == 0.0))]
    all_coords = np.radians(df[["reclat", "reclong"]].values)
    log_densities = kde_model.score_samples(all_coords)
    return float(np.max(np.exp(log_densities)))

max_density = get_max_density()

# 2. Define the density scoring function
def get_raw_density(lat, lon):
    click_coords = np.radians([[lat, lon]])
    log_density = kde_model.score_samples(click_coords)
    return float(np.exp(log_density)[0])

# 3. Create the interactive map
st.write(
    "Click anywhere on the map to query the **Relative Historical Discovery-Density Index** "
    "(0–100 scale) derived from NASA meteorite find records."
)

m = folium.Map(location=[0, 0], zoom_start=2)
map_data = st_folium(m, width=700, height=500)

# 4. Handle user interaction
if map_data and map_data.get("last_clicked"):
    clicked_lat = map_data["last_clicked"]["lat"]
    raw_lon = map_data["last_clicked"]["lng"]
    clicked_lon = ((raw_lon + 180) % 360) - 180

    raw_density_score = get_raw_density(clicked_lat, clicked_lon)

    # Dimensionless 0-100 relative index (spherical constant cancels in the ratio)
    relative_index = (raw_density_score / max_density) * 100.0

    st.subheader("Discovery-Density Results")
    st.write(f"**Normalized Coordinates:** {clicked_lat:.4f}°, {clicked_lon:.4f}°")

    st.metric(
        label="Relative Historical Discovery-Density Index (0–100)",
        value=f"{relative_index:.2f} / 100",
    )
    st.caption(
        f"Unnormalized Kernel Score: {raw_density_score:.6f} | "
        "Note: Reflects historical discovery and preservation concentration, "
        "not prospective astronomical impact probability."
    )