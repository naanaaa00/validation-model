import pandas as pd
import numpy as np
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier

# Load dataset
df = pd.read_csv("titanic.csv")

# Prepare raw features
X_raw = df[["Sex", "Age", "Pclass", "Fare"]].copy()
X_raw["Sex"] = X_raw["Sex"].map({"male": 0, "female": 1})  # encode
y = df["Survived"].copy()

loo = LeaveOneOut()
n_samples = len(X_raw)
n_neighbors = 3

errors = []
print_first = 3
print_last = 3
print_indices = set(list(range(1, print_first+1)) + list(range(n_samples - print_last + 1, n_samples + 1)))

knn_model = KNeighborsClassifier(n_neighbors=n_neighbors)

for i, (train_idx, test_idx) in enumerate(loo.split(X_raw), start=1):
    # split (keep copies)
    X_train = X_raw.iloc[train_idx].copy().reset_index(drop=True)
    X_test  = X_raw.iloc[test_idx].copy().reset_index(drop=True)
    y_train = y.iloc[train_idx].copy().reset_index(drop=True)
    y_test  = y.iloc[test_idx].copy().reset_index(drop=True)

    # --- Imputasi Age: hitung dari TRAIN saja (per Pclass), lalu isi pada train & test ---
    grp_mean = X_train.groupby("Pclass")["Age"].mean()
    overall_mean = X_train["Age"].mean()

    # isi Age di train
    X_train["Age"] = X_train.apply(
        lambda row: row["Age"] if pd.notna(row["Age"]) 
        else (grp_mean.get(row["Pclass"], overall_mean)), axis=1
    )

    # isi Age di test
    def fill_test_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        gm = grp_mean.get(row["Pclass"], np.nan)
        return gm if pd.notna(gm) else overall_mean

    X_test["Age"] = X_test.apply(fill_test_age, axis=1)

    # --- Catat min & max tiap atribut pada train ---
    min_vals = X_train.min()
    max_vals = X_train.max()

    # --- Normalisasi Min-Max berdasarkan TRAIN ---
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # --- Fit KNN & prediksi ---
    knn_model.fit(X_train_scaled, y_train)
    y_pred = knn_model.predict(X_test_scaled)
    error = int(y_pred[0] != int(y_test.values[0]))
    errors.append(error)

    # Jika termasuk 3 awal atau 3 akhir -> tampilkan debug detail
    if i in print_indices:
        neigh_dists, neigh_idx = knn_model.kneighbors(
            X_test_scaled, n_neighbors=n_neighbors, return_distance=True
        )
        neigh_dists = neigh_dists[0]
        neigh_idx = neigh_idx[0]  # positions relative to X_train (0..len(X_train)-1)

        print(f"\n=== Iterasi {i} (test original index {test_idx[0]}) ===")
        print("Min (train):", min_vals.to_dict())
        print("Max (train):", max_vals.to_dict())
        print("y_test:", int(y_test.values[0]), "| y_pred:", int(y_pred[0]), "| Error:", error)
        print("Test sample (features):", X_test.iloc[0].to_dict())
        print("Nearest neighbors (train_pos, original_train_index, dist, label, features):")
        for pos, dist in zip(neigh_idx, neigh_dists):
            orig_idx = train_idx[pos]  # original dataset index of that neighbor
            neigh_label = int(y_train.iloc[pos])
            neigh_feats = X_train.iloc[pos].to_dict()
            print(f"  pos={pos}, orig_idx={orig_idx}, dist={dist:.4f}, label={neigh_label}, feats={neigh_feats}")

# ringkasan
error_ratio = np.mean(errors)
print("\nTotal iterasi (LOO):", n_samples)
print("Error Ratio (LOO, k=3):", error_ratio)
