"""Machine learning from scratch: k-NN and k-means.

Every formula is written out directly - no numpy, no sklearn, just the
standard library. Part of my BIT Semester IV AI coursework (BIT252).
"""

import csv
import math


def euclidean(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def load_csv(path, label_last=True):
    """Loads a CSV with a header row. Values are floats; when label_last
    is True the final column is kept as the label string instead."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    features, labels = [], []
    for row in body:
        if not row:
            continue
        if label_last:
            features.append([float(v) for v in row[:-1]])
            labels.append(row[-1].strip())
        else:
            features.append([float(v) for v in row])
    return header, features, labels


def knn_classify(train_x, train_y, point, k=3):
    """Classifies a point by majority vote among its k nearest neighbours.
    Ties are broken alphabetically for determinism."""
    if not train_x or k < 1:
        raise ValueError("need training data and k >= 1")
    k = min(k, len(train_x))
    scored = sorted(zip(train_x, train_y),
                    key=lambda pair: euclidean(pair[0], point))
    votes = {}
    for _, label in scored[:k]:
        votes[label] = votes.get(label, 0) + 1
    best = max(votes.values())
    return sorted(label for label, n in votes.items() if n == best)[0]


def kmeans(points, k, max_iters=100):
    """Lloyd's algorithm. Returns (centroids, labels, iterations, inertia).

    The initial centroids are k points spread evenly through the list,
    which keeps the run deterministic. If a cluster empties, its centroid
    is left unchanged.
    """
    if not points or k < 1:
        raise ValueError("need points and k >= 1")
    k = min(k, len(points))
    dims = len(points[0])
    centroids = [list(points[(i * len(points)) // k]) for i in range(k)]
    labels = [0] * len(points)

    iterations = 0
    for iterations in range(1, max_iters + 1):
        changed = False

        for i, p in enumerate(points):
            best, best_d = 0, euclidean(p, centroids[0])
            for j in range(1, k):
                d = euclidean(p, centroids[j])
                if d < best_d:
                    best, best_d = j, d
            if labels[i] != best:
                labels[i] = best
                changed = True

        for j in range(k):
            members = [points[i] for i in range(len(points)) if labels[i] == j]
            if members:
                centroids[j] = [sum(m[d] for m in members) / len(members)
                                for d in range(dims)]

        if not changed:
            break

    inertia = sum(euclidean(points[i], centroids[labels[i]]) ** 2
                  for i in range(len(points)))
    return centroids, labels, iterations, inertia
