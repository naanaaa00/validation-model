import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Baca dataset Titanic
df = pd.read_csv("titanic.csv")

# 2. Ambil fitur dan label
X = df[['Sex', 'Age', 'Pclass', 'Fare']].copy()
y = df['Survived']

# 3. Imputasi Age dengan mean berdasarkan Pclass
X['Age'] = X.groupby('Pclass')['Age'].transform(lambda x: x.fillna(x.mean()))

# 4. One-hot encode kolom Sex
X = pd.get_dummies(X, columns=['Sex'], drop_first=True)

# 5. Siapkan K-Fold
kf = KFold(n_splits=10, shuffle=True, random_state=42)

accuracies = []
error_ratios = []

# 6. Loop tiap fold
fold = 1
for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    # Catat nilai min & max tiap atribut pada train_data
    min_vals = X_train.min()
    max_vals = X_train.max()
    print(f"\n=== Fold {fold} ===")
    print("Min tiap atribut:")
    print(min_vals)
    print("Max tiap atribut:")
    print(max_vals)

    # Normalisasi Min-Max berdasarkan train
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # KNN k=3
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    # Hitung akurasi & error ratio
    acc = accuracy_score(y_test, y_pred)
    err = 1 - acc
    print(f"Akurasi fold {fold}: {acc:.4f}, Error ratio: {err:.4f}")

    accuracies.append(acc)
    error_ratios.append(err)
    fold += 1

# 7. Hasil rata-rata
print("\n=== Hasil Rata-rata K-Fold (k=10) ===")
print(f"Rata-rata Accuracy   : {np.mean(accuracies):.4f}")
print(f"Rata-rata Error Ratio: {np.mean(error_ratios):.4f}")
