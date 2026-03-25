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


# Функція пошуку найближчого слова
def find_nearest_word(vec3d, df):
    """
    Повертає найближче слово до заданого 3D-вектора.
    
    vec3d: np.array форми (3,)
    df: DataFrame з колонками ['word', 'x', 'y', 'z']
    """
    # Витягуємо всі вектори
    vectors = df[['x', 'y', 'z']].values

    # Нормалізуємо
    vec_norm = vec3d / np.linalg.norm(vec3d)
    vectors_norm = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    # Косинусна подібність
    similarities = vectors_norm @ vec_norm

    # Індекс найближчого слова
    idx = np.argmax(similarities)

    return df.iloc[idx]['word'], similarities[idx]


# Приклади для перевірки

print("Приклад 1: слово 'country' ===")
vec_country = df_3d[df_3d['word'] == 'country'][['x','y','z']].values[0]
print(find_nearest_word(vec_country, df_3d))


print("\nПриклад 2: слово 'city' ===")
vec_city = df_3d[df_3d['word'] == 'city'][['x','y','z']].values[0]
print(find_nearest_word(vec_city, df_3d))


print("\nПриклад 3: середнє між 'country' і 'city' ===")
vec_mix = (vec_country + vec_city) / 2
print(find_nearest_word(vec_mix, df_3d))


print("\nПриклад 4: слово 'China' ===")
vec_china = df_3d[df_3d['word'] == 'China'][['x','y','z']].values[0]
print(find_nearest_word(vec_china, df_3d))
