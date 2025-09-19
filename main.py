import pandas as pd

# Baca dataset Titanic
df = pd.read_csv("titanic.csv")

# Imputasi Age dengan mean berdasarkan Pclass
df['Age'] = df.groupby('Pclass')['Age'].transform(lambda x: x.fillna(x.mean()))

# Simpan kembali ke file (overwrite file lama)
df.to_csv("titanic.csv", index=False)