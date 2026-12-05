import sys
import pickle
import numpy as np
import pandas as pd
import scipy
from scipy.integrate import quad
import sklearn
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import train_test_split, GroupShuffleSplit

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
CSV_PATH = "Meteorite_Landings.csv"
MODEL_OUT = "meteorite_kde_model.pkl"
SEED = 42
BANDWIDTHS = [0.001, 0.002, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50]
EARTH_RADIUS_KM = 6371.0
FIB_POINTS = 50_000  # Equal-area Fibonacci lattice for area-budget evaluation


# =============================================================================
# 2. SPHERICAL NORMALIZATION & HELPER FUNCTIONS
# =============================================================================
def spherical_norm_constant(h: float) -> float:
    """Exact spherical surface integral C(h) = 2*pi * int_0^pi exp(-theta^2 / (2h^2)) sin(theta) dtheta."""
    val, _ = quad(lambda theta: np.exp(-0.5 * (theta / h) ** 2) * np.sin(theta), 0.0, np.pi)
    return 2.0 * np.pi * val


def sklearn_norm_offset(h: float) -> float:
    """Extracts scikit-learn's internal log-normalization constant for a 1-point Haversine KDE."""
    dummy = KernelDensity(bandwidth=h, metric="haversine", kernel="gaussian")
    dummy.fit(np.array([[0.0, 0.0]]))
    return float(dummy.score_samples(np.array([[0.0, 0.0]]))[0])


def fit_spherical_kde(X_train_rad: np.ndarray, h: float):
    """Fits Haversine KDE and returns (model, log_correction) for exact nats/steradian scoring."""
    kde = KernelDensity(
        bandwidth=h,
        metric="haversine",
        kernel="gaussian",
        atol=1e-6,
        rtol=1e-4,
    )
    kde.fit(X_train_rad)
    c_h = spherical_norm_constant(h)
    offset = sklearn_norm_offset(h)
    # Subtract sklearn's Euclidean offset, then subtract ln(C(h))
    log_correction = -offset - np.log(c_h)
    return kde, log_correction, c_h


def score_spherical(kde, log_correction: float, X_eval_rad: np.ndarray) -> np.ndarray:
    """Returns exact spherical log-density ln(f_h(x)) in nats per steradian."""
    return kde.score_samples(X_eval_rad) + log_correction


def fibonacci_sphere(n_points: int = FIB_POINTS) -> np.ndarray:
    """Generates n_points equal-area coordinates (lat_rad, lon_rad) on the unit sphere."""
    idx = np.arange(n_points, dtype=float) + 0.5
    phi = np.arcsin(1.0 - 2.0 * idx / n_points)  # latitude in [-pi/2, pi/2]
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    lam = ((idx * golden_angle) % (2.0 * np.pi)) - np.pi  # longitude in [-pi, pi]
    return np.column_stack([phi, lam])


def area_budget_metrics(grid_scores: np.ndarray, test_scores: np.ndarray):
    """Computes Capture Rate @ Top 1% and 5% surface area, and Lift @ 1%."""
    thresh_1 = np.quantile(grid_scores, 0.99)
    thresh_5 = np.quantile(grid_scores, 0.95)
    cap_1 = float(np.mean(test_scores >= thresh_1) * 100.0)
    cap_5 = float(np.mean(test_scores >= thresh_5) * 100.0)
    lift_1 = cap_1 / 1.0
    return cap_1, cap_5, lift_1


# =============================================================================
# 3. COARSE EQUAL-AREA GRID HOTSPOT BASELINE
# =============================================================================
class CoarseGridHotspot:
    """Equal-area (sin(lat) x lon) histogram baseline with Laplace smoothing."""

    def __init__(self, n_lat_bins: int = 18, n_lon_bins: int = 36, alpha: float = 1.0):
        self.n_lat = n_lat_bins
        self.n_lon = n_lon_bins
        self.alpha = alpha
        self.n_cells = n_lat_bins * n_lon_bins
        self.cell_area_sr = (4.0 * np.pi) / self.n_cells
        self.log_density = None

    def _bin_indices(self, X_rad: np.ndarray):
        sin_lat = np.clip(np.sin(X_rad[:, 0]), -1.0, 1.0)
        lon = X_rad[:, 1]
        i_lat = np.clip(((sin_lat + 1.0) / 2.0 * self.n_lat).astype(int), 0, self.n_lat - 1)
        i_lon = np.clip(((lon + np.pi) / (2.0 * np.pi) * self.n_lon).astype(int), 0, self.n_lon - 1)
        return i_lat, i_lon

    def fit(self, X_train_rad: np.ndarray):
        counts = np.zeros((self.n_lat, self.n_lon), dtype=float)
        i_lat, i_lon = self._bin_indices(X_train_rad)
        np.add.at(counts, (i_lat, i_lon), 1.0)
        probs = (counts + self.alpha) / (len(X_train_rad) + self.alpha * self.n_cells)
        self.log_density = np.log(probs / self.cell_area_sr)
        return self

    def score_samples(self, X_eval_rad: np.ndarray) -> np.ndarray:
        i_lat, i_lon = self._bin_indices(X_eval_rad)
        return self.log_density[i_lat, i_lon]


# =============================================================================
# 4. DATASET AUDIT & CLEANING (TABLE I)
# =============================================================================
df_raw = pd.read_csv(CSV_PATH)
n_raw = len(df_raw)

df_nonnull = df_raw.dropna(subset=["reclat", "reclong"]).copy()
n_missing = n_raw - len(df_nonnull)

mask_zero = (df_nonnull["reclat"] == 0.0) & (df_nonnull["reclong"] == 0.0)
n_zero = int(mask_zero.sum())
df_clean = df_nonnull[~mask_zero].copy()
n_valid = len(df_clean)

# Audit exact and rounded (0.01 deg) duplicates
n_exact_dupes = int(df_clean.duplicated(subset=["reclat", "reclong"]).sum())
n_unique_exact = n_valid - n_exact_dupes
n_unique_001 = len(
    df_clean.assign(
        lat_r=df_clean["reclat"].round(2),
        lon_r=df_clean["reclong"].round(2),
    ).drop_duplicates(subset=["lat_r", "lon_r"])
)

print("\n=== TABLE I: DATASET CLEANING & COORDINATE AUDIT ===")
print(f"Raw NASA CSV snapshot          : {n_raw:,}")
print(f"Missing reclat or reclong      : {n_missing:,} removed | {len(df_nonnull):,} remaining")
print(f"Invalid (0, 0) placeholders    : {n_zero:,} removed | {n_valid:,} remaining")
print(f"Exact duplicate (lat, lon)     : {n_exact_dupes:,} duplicates | {n_unique_exact:,} unique coords")
print(f"Rounded 0.01-deg unique cells  : {n_unique_001:,} unique cells")
print(f"Final Analytic Dataset (all)   : {n_valid:,}")

# Convert to radians
X_rad = np.radians(df_clean[["reclat", "reclong"]].to_numpy())

# =============================================================================
# 5. DATA PARTITIONING: RANDOM SPLIT vs. 10x10 SPATIAL BLOCK HOLDOUT
# =============================================================================
# A. 60-20-20 Random Split
X_tr_rand, X_tmp_rand = train_test_split(X_rad, test_size=0.40, random_state=SEED)
X_va_rand, X_te_rand = train_test_split(X_tmp_rand, test_size=0.50, random_state=SEED)

# B. 60-20-20 Spatial Block Holdout (10 deg x 10 deg blocks)
block_lat = np.floor(df_clean["reclat"].to_numpy() / 10.0).astype(int)
block_lon = np.floor(df_clean["reclong"].to_numpy() / 10.0).astype(int)
spatial_groups = block_lat * 1000 + block_lon

gss1 = GroupShuffleSplit(n_splits=1, test_size=0.40, random_state=SEED)
tr_idx, tmp_idx = next(gss1.split(X_rad, groups=spatial_groups))

gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
va_rel, te_rel = next(gss2.split(X_rad[tmp_idx], groups=spatial_groups[tmp_idx]))
va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]

X_tr_spat, X_va_spat, X_te_spat = X_rad[tr_idx], X_rad[va_idx], X_rad[te_idx]

print(f"\nRandom split sizes  : Train={len(X_tr_rand):,}, Val={len(X_va_rand):,}, Test={len(X_te_rand):,}")
print(f"Spatial block sizes : Train={len(X_tr_spat):,}, Val={len(X_va_spat):,}, Test={len(X_te_spat):,}")

# =============================================================================
# 6. BANDWIDTH TUNING (TABLE II & FIG. 1)
# =============================================================================
print("\n=== TABLE II: BANDWIDTH TUNING (MEAN SPHERICAL LOG-SCORE, nats/sr) ===")
print(f"{'h (rad)':>8} | {'Radius (km)':>11} | {'Random Val':>12} | {'Spatial Val':>12}")
print("-" * 52)

rand_scores, spat_scores = {}, {}
for h in BANDWIDTHS:
    kde_r, corr_r, _ = fit_spherical_kde(X_tr_rand, h)
    s_r = float(np.mean(score_spherical(kde_r, corr_r, X_va_rand)))
    rand_scores[h] = s_r

    kde_s, corr_s, _ = fit_spherical_kde(X_tr_spat, h)
    s_s = float(np.mean(score_spherical(kde_s, corr_s, X_va_spat)))
    spat_scores[h] = s_s

    print(f"{h:8.3f} | {h * EARTH_RADIUS_KM:11.1f} | {s_r:12.4f} | {s_s:12.4f}")

best_h_rand = max(rand_scores, key=rand_scores.get)
best_h_spat = max(spat_scores, key=spat_scores.get)
print(f"\nBest h (Random)  : {best_h_rand} rad ({best_h_rand * EARTH_RADIUS_KM:.1f} km)")
print(f"Best h (Spatial) : {best_h_spat} rad ({best_h_spat * EARTH_RADIUS_KM:.1f} km)")

# =============================================================================
# 7. FINAL TEST EVALUATION & AREA-BUDGET RECOVERY (TABLE III)
# =============================================================================
grid_rad = fibonacci_sphere(FIB_POINTS)

# 1. Uniform-Area Baseline
unif_ll = -np.log(4.0 * np.pi)

# 2. Coarse Grid Hotspot Baseline (evaluated on Spatial Test for fair geographic generalization)
grid_model = CoarseGridHotspot(n_lat_bins=18, n_lon_bins=36, alpha=1.0).fit(X_tr_spat)
grid_te_scores = grid_model.score_samples(X_te_spat)
grid_map_scores = grid_model.score_samples(grid_rad)
g_cap1, g_cap5, g_lift1 = area_budget_metrics(grid_map_scores, grid_te_scores)

# 3. Haversine KDE (Random Split)
kde_r_best, corr_r_best, _ = fit_spherical_kde(X_tr_rand, best_h_rand)
r_te_scores = score_spherical(kde_r_best, corr_r_best, X_te_rand)
r_map_scores = score_spherical(kde_r_best, corr_r_best, grid_rad)
r_cap1, r_cap5, r_lift1 = area_budget_metrics(r_map_scores, r_te_scores)

# Verify numerical spherical normalization on Fibonacci grid: mean(f) * 4*pi should be ~1.0
integral_check = float(np.mean(np.exp(r_map_scores)) * 4.0 * np.pi)

# 4. Haversine KDE (Spatial Block Holdout)
kde_s_best, corr_s_best, _ = fit_spherical_kde(X_tr_spat, best_h_spat)
s_te_scores = score_spherical(kde_s_best, corr_s_best, X_te_spat)
s_map_scores = score_spherical(kde_s_best, corr_s_best, grid_rad)
s_cap1, s_cap5, s_lift1 = area_budget_metrics(s_map_scores, s_te_scores)

print("\n=== TABLE III: TEST EVALUATION & AREA-BUDGET RECOVERY ===")
print(f"{'Model (Split)':<25} | {'Mean L':>8} | {'Cap@1%':>7} | {'Cap@5%':>7} | {'Lift@1%':>7}")
print("-" * 68)
print(f"{'Uniform-Area Baseline':<25} | {unif_ll:8.4f} | {'1.0%':>7} | {'5.0%':>7} | {'1.0x':>7}")
print(f"{'Coarse Grid Hotspot':<25} | {np.mean(grid_te_scores):8.4f} | {g_cap1:6.1f}% | {g_cap5:6.1f}% | {g_lift1:6.1f}x")
print(f"{'Haversine KDE (Random)':<25} | {np.mean(r_te_scores):8.4f} | {r_cap1:6.1f}% | {r_cap5:6.1f}% | {r_lift1:6.1f}x")
print(f"{'Haversine KDE (Spatial)':<25} | {np.mean(s_te_scores):8.4f} | {s_cap1:6.1f}% | {s_cap5:6.1f}% | {s_lift1:6.1f}x")
print(f"\nSpherical normalization check (integral over S^2): {integral_check:.6f} (target = 1.000000)")

# =============================================================================
# 8. EXPORT SERIALIZED MODEL & PRINT PINNED VERSIONS
# =============================================================================
# Save the spatially-validated model (or full-data refit at best_h_spat) for app.py
with open(MODEL_OUT, "wb") as f:
    pickle.dump(kde_s_best, f)
print(f"\nSaved serialized model to {MODEL_OUT} (bandwidth h={best_h_spat} rad)")

print("\n=== PINNED VERSIONS FOR SECTION VI ===")
print(f"python=={sys.version.split()[0]}")
print(f"pandas=={pd.__version__}")
print(f"numpy=={np.__version__}")
print(f"scikit-learn=={sklearn.__version__}")
print(f"scipy=={scipy.__version__}")