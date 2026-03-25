import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import pickle

# Завантажуємо pickle
with open("word_embeddings_subset.p", "rb") as f:
    data = pickle.load(f) # data — наш словник embedding'ів
                          # приклад: data["country"] -> np.ndarray(300,)

# Перевірка
print("Loaded:", type(data), "with", len(data), "words")

# Готуємо матрицю, витягуючи слова та вектори
words = list(data.keys())
vectors = np.array([data[w] for w in words])   # shape: (N, 300)

print("Vectors shape:", vectors.shape)

# PCA до 3 компонентів
pca = PCA(n_components=3)
vectors_3d = pca.fit_transform(vectors)        # shape: (N, 3)

# Створюємо DataFrame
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


# Функція обчислення cross product + пошук найближчого слова
def cross_word(word1, word2, df):
    """
    Обчислює векторний добуток між двома словами
    і повертає найближче слово до отриманого вектора.
    Якщо якогось слова немає у словнику — повертає повідомлення.
    """
    if word1 not in df['word'].values:
        return f"Слова '{word1}' немає у словнику", None, None
    if word2 not in df['word'].values:
        return f"Слова '{word2}' немає у словнику", None, None

    v1 = df[df['word'] == word1][['x','y','z']].values[0]
    v2 = df[df['word'] == word2][['x','y','z']].values[0]

    cross_vec = np.cross(v1, v2)
    nearest_word, similarity = find_nearest_word(cross_vec, df)
    return nearest_word, similarity, cross_vec


pairs = [
    ("country", "city"),
    ("China", "Iraq"),
    ("oil", "economy"), 
    ("war", "peace"), 
    ("China", "oil")
]

for w1, w2 in pairs:
    print(f"\n=== {w1} × {w2} ===")
    nearest, sim, vec = cross_word(w1, w2, df_3d)
    
    # Якщо слова немає у словнику
    if sim is None:
        print("Результат:", nearest)
        continue
    
    print("Ортогональне слово:", nearest)
    print("Косинусна подібність:", round(sim, 4))


# Функція для обчислення кута між словами
import numpy as np

def angle_between_words(word1, word2, df):
    """
    Обчислює кут між двома словами у градусах.
    Якщо слово відсутнє — повертає None.
    """
    if word1 not in df['word'].values:
        return f"Слова '{word1}' немає у словнику", None
    if word2 not in df['word'].values:
        return f"Слова '{word2}' немає у словнику", None

    v1 = df[df['word'] == word1][['x','y','z']].values[0]
    v2 = df[df['word'] == word2][['x','y','z']].values[0]

    # косинус кута
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))

    # числові похибки можуть давати значення >1 або <−1
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    angle = np.degrees(np.arccos(cos_theta))
    return angle, cos_theta

for w1, w2 in pairs:
    angle, cos_val = angle_between_words(w1, w2, df_3d)
    print(f"\n=== Кут між '{w1}' і '{w2}' ===")
    if cos_val is None:
        print(angle)
    else:
        print(f"Кут: {round(angle, 2)}°")
        print(f"Косинус: {round(cos_val, 4)}")
