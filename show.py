import pandas as pd

# Baca file titanic.csv
df = pd.read_csv("titanic.csv")

# Lihat 5 baris pertama
print("=== 5 Data Awal ===")
print(df.head())
