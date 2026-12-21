"""Checks for the AI toolkit - run: python3 test_ai.py"""

import ml
import search

# --- maze solving ---

FORCED_MAZE = """
#############
#S..........#
##########..#
#...........#
#..##########
#..........G#
#############
"""

BLOCKED_MAZE = """
#####
#S#G#
#####
"""

grid, start, goal = search.read_maze(FORCED_MAZE)
results = {}
for name, fn in (("BFS", search.bfs), ("DFS", search.dfs),
                 ("IDS", search.ids), ("A*", search.astar)):
    path, explored = fn(grid, start, goal)
    results[name] = (path, explored)
    assert path is not None, name

# BFS, IDS, and A* are optimal: they must agree on the shortest length
optimal = {name: len(results[name][0]) for name in ("BFS", "IDS", "A*")}
assert len(set(optimal.values())) == 1

# DFS finds a path too, but it is allowed to be longer
assert len(results["DFS"][0]) >= optimal["BFS"]

# every solver must travel from S to G
assert all(p[0] == start and p[-1] == goal for p, _ in results.values())

# every step of every path must be adjacent and never pass a wall
for name, (p, _) in results.items():
    for i in range(1, len(p)):
        dr = abs(p[i][0] - p[i - 1][0])
        dc = abs(p[i][1] - p[i - 1][1])
        assert dr + dc == 1, name
        assert grid[p[i][0]][p[i][1]] != "#", name

path = results["A*"][0]

# IDS re-expands across depth iterations, so it explores at least BFS
assert len(results["IDS"][1]) >= len(results["BFS"][1])

# rendering marks the path
rendered = search.render(grid, path)
assert "*" in rendered

# a blocked maze has no solution for any solver
grid2, start2, goal2 = search.read_maze(BLOCKED_MAZE)
for name, fn in (("BFS", search.bfs), ("DFS", search.dfs),
                 ("IDS", search.ids), ("A*", search.astar)):
    path2, _ = fn(grid2, start2, goal2)
    assert path2 is None, name

# the shipped sample maze is solvable
with open("data/maze.txt") as f:
    grid3, start3, goal3 = search.read_maze(f.read())
p3, _ = search.bfs(grid3, start3, goal3)
assert p3 is not None

# --- k-NN ---

xs = [(0.0, 0.0), (0.1, 0.0), (10.0, 10.0), (10.1, 10.0)]
ys = ["a", "a", "b", "b"]
assert ml.knn_classify(xs, ys, (0.0, 0.0), k=3) == "a"
assert ml.knn_classify(xs, ys, (10.0, 10.0), k=3) == "b"
# equidistant tie between 'a' and 'b' -> alphabetical, deterministic
assert ml.knn_classify([(0.0, 0.0)], ["a"], (5.0, 5.0), k=1) == "a"
tie_x = [(0.0, 0.0), (10.0, 10.0)]
tie_y = ["b", "a"]
assert ml.knn_classify(tie_x, tie_y, (5.0, 5.0), k=2) == "a"

# --- k-means ---

blob_a = [(1.0, 1.0), (1.2, 1.4), (0.8, 1.2)]
blob_b = [(9.0, 1.0), (9.2, 1.3), (8.9, 0.9)]
blob_c = [(5.0, 9.0), (5.2, 9.3), (4.9, 8.8)]
points = blob_a + blob_b + blob_c
centroids, labels, iterations, inertia = ml.kmeans(points, k=3)

assert len(centroids) == 3
assert len(set(labels)) == 3
# each original blob must end up entirely in one cluster
assert len(set(labels[0:3])) == 1
assert len(set(labels[3:6])) == 1
assert len(set(labels[6:9])) == 1
assert iterations <= 100 and inertia > 0

# k larger than the number of distinct clusters must not crash
c2, l2, i2, in2 = ml.kmeans(points, k=5)
assert len(c2) == 5 and len(l2) == len(points)

# --- CSV loading ---

_, fxs, fys = ml.load_csv("data/students_knn.csv")
assert len(fxs) == len(fys) and len(fxs) > 0
assert all(isinstance(v, float) for row in fxs for v in row)
assert set(fys) <= {"pass", "fail"}

_, cpoints, clabels = ml.load_csv("data/clusters.csv", label_last=False)
assert len(cpoints) > 0 and clabels == []

print("all tests passed")
