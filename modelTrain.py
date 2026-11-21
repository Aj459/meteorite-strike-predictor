from sklearn.model_selection import train_test_split
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KernelDensity
import pickle

data = pd.read_csv('Meteorite_Landings.csv')
st.dataframe(data)
# Drop rows where coordinate data is missing
data = data.dropna(subset=['reclat', 'reclong'])
#coinvert coordinates to radians for KDE
coords = np.radians(data[['reclat', 'reclong']].values)
#split the data into training and testing sets
train_coords, temp_coords = train_test_split(coords, test_size=0.4, random_state=42)
val_coords, test_coords = train_test_split(temp_coords, test_size=0.5, random_state=42)
# We test a few bandwidths to see which smooths the data best without overfitting
bandwidths = [0.01, 0.05, 0.1, 0.2, 0.5]
best_bw = None
best_score = -np.inf

print("--- Validation Phase ---")
for bw in bandwidths:
    kde_temp = KernelDensity(bandwidth=bw, kernel='gaussian', metric='haversine')
    kde_temp.fit(train_coords)
    
    # Evaluate on the validation set using total log-likelihood
    score = kde_temp.score(val_coords) 
    print(f"Bandwidth {bw}: Validation Log-Likelihood = {score:.2f}")
    
    if score > best_score:
        best_score = score
        best_bw = bw

print(f"\nSelected Best Bandwidth: {best_bw}")
final_kde = KernelDensity(bandwidth=best_bw, kernel='gaussian', metric='haversine')
final_kde.fit(train_coords)

test_total_log_likelihood = final_kde.score(test_coords)
test_avg_log_likelihood = test_total_log_likelihood / len(test_coords)

print("\n--- Test Evaluation ---")
print(f"Total Test Log-Likelihood: {test_total_log_likelihood:.2f}")
print(f"Average Log-Likelihood per strike: {test_avg_log_likelihood:.4f}")

model_filename = 'meteorite_kde_model.pkl'
with open(model_filename, 'wb') as file:
    pickle.dump(final_kde, file)

print(f"\nModel successfully saved to {model_filename}")