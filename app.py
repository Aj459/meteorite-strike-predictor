import streamlit as st
import pandas as pd
import numpy as np
import pickle
import folium
from streamlit_folium import st_folium

st.title("Meteorite Strike Probability Predictor")

# 1. Load the pre-trained KDE model

@st.cache_resource # This caches the model so it only loads once
def load_model():
    with open('meteorite_kde_model.pkl', 'rb') as file:
        return pickle.load(file)

kde_model = load_model()

@st.cache_data
def get_max_density():
    df = pd.read_csv('Meteorite_Landings.csv').dropna(subset=['reclat', 'reclong'])
    all_coords = np.radians(df[['reclat', 'reclong']].values)
    log_densities = kde_model.score_samples(all_coords)
    return np.max(np.exp(log_densities))

max_density = get_max_density()

# 2. Define the prediction function
def get_strike_likelihood(lat, lon):
    click_coords = np.radians([[lat, lon]])
    log_density = kde_model.score_samples(click_coords)
    return np.exp(log_density)[0]

# 3. Create the interactive map
st.write("Click anywhere on the map to calculate strike likelihood based on historical data.")

# Initialize a base map centered globally
m = folium.Map(location=[0, 0], zoom_start=2)

# Render the map and capture map clicks
map_data = st_folium(m, width=700, height=500)

# 4. Handle the user interaction
if map_data and map_data.get("last_clicked"):
    clicked_lat = map_data["last_clicked"]["lat"]
    raw_lon = map_data["last_clicked"]["lng"]
    clicked_lon = ((raw_lon + 180) % 360) - 180
    
    raw_density_score = get_strike_likelihood(clicked_lat, clicked_lon)
    
    # Normalize the score to a percentage
    relative_probability = (raw_density_score / max_density) * 100
    
    st.subheader("Prediction Results")
    st.write(f"**Coordinates:** {clicked_lat:.4f}, {clicked_lon:.4f}")
    
    # Display the new intuitive percentage
    st.metric(label="Relative Likelihood", value=f"{relative_probability:.4f}%")
    st.caption(f"Raw Density Score: {raw_density_score:.6f}")