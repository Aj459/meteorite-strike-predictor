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
    df = df[~((df["reclat"] == 0.0) & (df["reclong"] == 0.0))]
    df = df.assign(
        lat_r=df["reclat"].round(0),
        lon_r=df["reclong"].round(0),
    ).drop_duplicates(subset=["lat_r", "lon_r"])
    all_coords = np.radians(df[["reclat", "reclong"]].values)
    log_densities = kde_model.score_samples(all_coords)
    return float(np.max(np.exp(log_densities)))

max_density = get_max_density()

# 2. Define the density scoring function
def get_raw_density(lat, lon):
    click_coords = np.radians([[lat, lon]])
    log_density = kde_model.score_samples(click_coords)
    return float(np.exp(log_density)[0])

# Track the last clicked coordinates
if "clicked_coords" not in st.session_state:
    st.session_state.clicked_coords = None

# 3. Create the interactive map and marker layer
st.write(
    "Click anywhere on the map to drop a pin and query the **Relative Historical "
    "Discovery-Density Index** (0–100 scale) derived from NASA meteorite find records."
)

m = folium.Map(location=[0, 0], zoom_start=2)
fg = folium.FeatureGroup(name="Selected Location")

if st.session_state.clicked_coords is not None:
    lat, lon = st.session_state.clicked_coords
    raw_score = get_raw_density(lat, lon)
    rel_index = (raw_score / max_density) * 100.0
    folium.Marker(
        location=[lat, lon],
        tooltip=f"Index: {rel_index:.2f} / 100",
        popup=f"Lat: {lat:.4f}°, Lon: {lon:.4f}°<br>Index: {rel_index:.2f} / 100",
        icon=folium.Icon(color="red", icon="info-sign"),
    ).add_to(fg)

map_data = st_folium(m, feature_group_to_add=fg, width=700, height=500)

# 4. Update pin when a new location is clicked
if map_data and map_data.get("last_clicked"):
    clicked_lat = map_data["last_clicked"]["lat"]
    raw_lon = map_data["last_clicked"]["lng"]
    clicked_lon = ((raw_lon + 180) % 360) - 180
    new_coords = (clicked_lat, clicked_lon)

    if new_coords != st.session_state.clicked_coords:
        st.session_state.clicked_coords = new_coords
        st.rerun()

# 5. Display results for the pinned location
if st.session_state.clicked_coords is not None:
    lat, lon = st.session_state.clicked_coords
    raw_density_score = get_raw_density(lat, lon)
    relative_index = (raw_density_score / max_density) * 100.0

    st.subheader("Discovery-Density Results")
    st.write(f"**Normalized Coordinates:** {lat:.4f}°, {lon:.4f}°")

    st.metric(
        label="Relative Historical Discovery-Density Index (0–100)",
        value=f"{relative_index:.2f} / 100",
    )
    st.caption(
        f"Unnormalized Kernel Score: {raw_density_score:.6f} | "
        "Note: Reflects historical discovery and preservation concentration, "
        "not prospective astronomical impact probability."
    )