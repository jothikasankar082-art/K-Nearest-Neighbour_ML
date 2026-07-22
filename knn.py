import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# STEP 1: Training Data
# -----------------------------
# Class 0 (Blue)
X_blue = np.array([
    [1, 2],
    [2, 3],
    [3, 1],
    [2, 1]
])

# Class 1 (Red)
X_red = np.array([
    [6, 5],
    [7, 7],
    [8, 6],
    [7, 5]
])

# Labels
y_blue = np.zeros(len(X_blue))
y_red = np.ones(len(X_red))

# Combine data
X_train = np.vstack((X_blue, X_red))
y_train = np.hstack((y_blue, y_red))

# -----------------------------
# STEP 2: New Data Point
# -----------------------------
new_point = np.array([2,3])
K = 3

# -----------------------------
# STEP 3: Distance Function
# -----------------------------
def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))

# Calculate distances
distances = []
for i in range(len(X_train)):
    d = euclidean_distance(new_point, X_train[i])
    distances.append((d, y_train[i]))

# Sort by distance
distances.sort(key=lambda x: x[0])

# Take K nearest neighbors
k_neighbors = distances[:K]

# -----------------------------
# STEP 4: Voting
# -----------------------------
labels = [label for _, label in k_neighbors]
prediction = max(set(labels), key=labels.count)

print("Predicted Class:", "Red" if prediction == 1 else "Blue")

# -----------------------------
# STEP 5: Visualization
# -----------------------------
plt.scatter(X_blue[:,0], X_blue[:,1], color='blue', label='Class Blue')
plt.scatter(X_red[:,0], X_red[:,1], color='red', label='Class Red')
plt.scatter(new_point[0], new_point[1], color='green', s=200, marker='*', label='New Point')

# Draw lines to K neighbors
for d, label in k_neighbors:
    idx = list(distances).index((d, label))
    plt.plot(
        [new_point[0], X_train[idx][0]],
        [new_point[1], X_train[idx][1]],
        'k--'
    )
    plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("KNN Classification using Matplotlib")
plt.legend()
plt.grid(True)
plt.show()

