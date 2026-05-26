import random
import math
import matplotlib.pyplot as plt

# =========================
# 1. Генерація даних
# =========================
N = 5000 
data = [(random.random(), random.random()) for _ in range(N)]

# =========================
# 2. Відстань
# =========================
def distance(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)

# =========================
# 3. K-means
# =========================
def kmeans(data, K, iterations=100):
    centers = random.sample(data, K)
    for _ in range(iterations):
        clusters = [[] for _ in range(K)]
        for point in data:
            min_dist = distance(point, centers[0])
            index = 0
            for i in range(1, K):
                d = distance(point, centers[i])
                if d < min_dist:
                    min_dist = d
                    index = i
            clusters[index].append(point)
        new_centers = []
        for cluster in clusters:
            if len(cluster) == 0:
                new_centers.append(random.choice(data))
            else:
                x_sum = sum(p[0] for p in cluster)
                y_sum = sum(p[1] for p in cluster)
                new_centers.append((x_sum / len(cluster), y_sum / len(cluster)))
        if new_centers == centers:
            break
        centers = new_centers
    return clusters, centers

# =========================
# 4. Простий метод (фільтр малих кластерів)
# =========================
def simple_method_filtered(data, radius, min_points=5):
    used = [False] * len(data)
    clusters = []
    for i in range(len(data)):
        if used[i]:
            continue
        cluster = [data[i]]
        used[i] = True
        for j in range(i + 1, len(data)):
            if not used[j] and distance(data[i], data[j]) < radius:
                cluster.append(data[j])
                used[j] = True
        if len(cluster) >= min_points:
            clusters.append(cluster)
    centers = []
    for cluster in clusters:
        x_sum = sum(p[0] for p in cluster)
        y_sum = sum(p[1] for p in cluster)
        centers.append((x_sum / len(cluster), y_sum / len(cluster)))
    return clusters, centers

# =========================
# 5. Якість
# =========================
def quality(clusters, centers):
    total = 0
    count = 0
    for i in range(len(clusters)):
        for point in clusters[i]:
            total += distance(point, centers[i])
            count += 1
    return total / count

# =========================
# 6. Запуск обох методів
# =========================
K = 4
clusters1, centers1 = kmeans(data, K)
q1 = quality(clusters1, centers1)

clusters2, centers2 = simple_method_filtered(data, radius=0.6, min_points=5)
q2 = quality(clusters2, centers2)

# =========================
# 7. Вивід
# =========================
print("K-means:")
print("Clusters:", len(clusters1))
print("Quality:", q1)

print("\nSimple Method (filtered):")
print("Clusters:", len(clusters2))
print("Quality:", q2)

# =========================
# 8. ГРАФІКИ
# =========================
colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown', 'cyan', 'magenta']

# --- K-means ---
plt.figure(figsize=(8, 6))
for i in range(len(clusters1)):
    xs = [p[0] for p in clusters1[i]]
    ys = [p[1] for p in clusters1[i]]
    plt.scatter(xs, ys, color=colors[i % len(colors)], s=10, alpha=0.6)
cx = [c[0] for c in centers1]
cy = [c[1] for c in centers1]
plt.scatter(cx, cy, color='black', marker='X', s=200, label='Centers')
plt.title("K-means Clustering")
plt.legend()
plt.show()

# --- Simple Method ---
plt.figure(figsize=(8, 6))
for i in range(len(clusters2)):
    xs = [p[0] for p in clusters2[i]]
    ys = [p[1] for p in clusters2[i]]
    plt.scatter(xs, ys, color=colors[i % len(colors)], s=10, alpha=0.6)
cx2 = [c[0] for c in centers2]
cy2 = [c[1] for c in centers2]
plt.scatter(cx2, cy2, color='black', marker='X', s=200, label='Centers')
plt.title("Simple Method Clustering (filtered)")
plt.legend()
plt.show()