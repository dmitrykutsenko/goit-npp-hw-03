import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import pickle

# 1. Завантажуємо pickle
with open("word_embeddings_subset.p", "rb") as f:
    data = pickle.load(f) # data — наш словник embedding'ів
                          # приклад: data["country"] -> np.ndarray(300,)

# Перевірка
print("Loaded:", type(data), "with", len(data), "words")

# 2. Готуємо матрицю, витягуючи слова та вектори
words = list(data.keys())
vectors = np.array([data[w] for w in words])   # shape: (N, 300)

print("Vectors shape:", vectors.shape)

# 3. PCA до 3 компонентів
pca = PCA(n_components=3)
vectors_3d = pca.fit_transform(vectors)        # shape: (N, 3)

# 4. Створюємо DataFrame
df_3d = pd.DataFrame({
    "word": words,
    "x": vectors_3d[:, 0],
    "y": vectors_3d[:, 1],
    "z": vectors_3d[:, 2]
})

df_3d.head()

try:
    print(type(data))
    print(len(data))
    print(list(data.keys())[:5])
except Exception as e:
    print("ERROR:", e)


