import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#вихідні дані
labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
points = np.array([
    [1, 1],  # A
    [2, 3],  # B
    [4, 2],  # C
    [5, 1],  # D
    [6, 1],  # E
    [1, 4],  # F
    [6, 5]   # G
], dtype=float)

#початкові центроїди(k=2): точка B(2; 3) та D(5; 1)
centroids = np.array([
    [2.0, 3.0],  # C1
    [5.0, 1.0]   # C2
])

iteration = 1
while True:
    #квадрати евклідових відстаней до центроїдів
    d2_c1 = np.sum((points - centroids[0]) ** 2, axis=1)
    d2_c2 = np.sum((points - centroids[1]) ** 2, axis=1)
    
    #визначення кластера (0 -> K1, 1 -> K2)
    clusters = np.where(d2_c1 <= d2_c2, 'K1', 'K2')
    
    #вивід таблиці ітерації
    df = pd.DataFrame({
        'Точка': labels,
        'X': points[:, 0].astype(int),
        'Y': points[:, 1].astype(int),
        'd^2 до C1': np.round(d2_c1, 2),
        'd^2 до C2': np.round(d2_c2, 2),
        'Кластер': clusters
    })
    print(f"\n--- ІТЕРАЦІЯ {iteration} ---")
    print(f"Поточні центроїди: C1={np.round(centroids[0], 2)}, C2={np.round(centroids[1], 2)}")
    print(df.to_string(index=False))
    
    #перерахунок нових центроїдів
    new_centroids = np.array([
        points[clusters == 'K1'].mean(axis=0),
        points[clusters == 'K2'].mean(axis=0)
    ])
    
    #умова зупинки: центроїди перестали змінюватися
    if np.allclose(centroids, new_centroids):
        print("\nАлгоритм зійшовся! Склад кластерів не змінився.")
        break
        
    centroids = new_centroids
    iteration += 1

#візуалізація результату
colors = {'K1': 'royalblue', 'K2': 'darkorange'}
plt.figure(figsize=(6, 5))

for i, label in enumerate(labels):
    c = clusters[i]
    plt.scatter(points[i, 0], points[i, 1], color=colors[c], s=100)
    plt.text(points[i, 0] + 0.12, points[i, 1] + 0.1, f"{label} ({c})", fontsize=10)

plt.scatter(centroids[:, 0], centroids[:, 1], color='red', marker='X', s=180, label='Центроїди')
plt.title('Результат кластеризації k-means (k=2)')
plt.xlabel('X')
plt.ylabel('Y')
plt.xlim(0, 7)
plt.ylim(0, 6)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.show()