import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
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
X = pd.get_dummies(X, columns=['Sex'], drop_first=True)  # menghasilkan kolom Sex_male

# 5. Split data 70% train, 30% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 6. Normalisasi Min-Max berdasarkan train
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)  # min & max dari train dicatat
X_test_scaled = scaler.transform(X_test)       # gunakan min & max dari train

# Catat nilai min & max tiap atribut
min_vals = X_train.min()
max_vals = X_train.max()
print("=== Min tiap atribut ===")
print(min_vals)
print("\n=== Max tiap atribut ===")
print(max_vals)

# 7. Klasifikasi k-NN (k=3)
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train_scaled, y_train)

# Prediksi
y_pred = knn.predict(X_test_scaled)

# 8. Hitung error ratio
accuracy = accuracy_score(y_test, y_pred)
error_ratio = 1 - accuracy

print(f"\nAccuracy     : {accuracy:.4f}")
print(f"Error Ratio  : {error_ratio:.4f}")
