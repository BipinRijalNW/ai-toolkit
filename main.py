"""AI Toolkit - menu-driven entry point.

Three tools: maze solving with four search algorithms, k-NN
classification, and k-means clustering. Pure standard library.

Originally built as my Semester IV AI coursework project (BIT252)
for the BIT programme at Tribhuvan University.
"""

import ml
import search


def tool_maze():
    path = input("Maze file (blank = data/maze.txt): ").strip() or "data/maze.txt"
    try:
        with open(path) as f:
            grid, start, goal = search.read_maze(f.read())
    except (IOError, ValueError) as e:
        print("  %s" % e)
        return

    solvers = (
        ("BFS", search.bfs),
        ("DFS", search.dfs),
        ("IDS", search.ids),
        ("A*", search.astar),
    )
    results = []
    for name, fn in solvers:
        found, explored = fn(grid, start, goal)
        results.append((name, found, len(explored)))

    print()
    print("%-10s %-13s %s" % ("Algorithm", "Path length", "Nodes explored"))
    for name, found, count in results:
        print("%-10s %-13s %d" % (name,
                                  len(found) if found else "not found",
                                  count))

    path_found, explored = search.astar(grid, start, goal)
    if path_found:
        print("\nA* search map ('*' = path, 'o' = explored):")
        print(search.render(grid, path_found, explored))


def tool_knn():
    print("\nPredicting a student's result from study and practice hours.")
    try:
        _, train_x, train_y = ml.load_csv("data/students_knn.csv")
    except IOError as e:
        print("  could not read the data file: %s" % e)
        return
    print("Trained on %d students." % len(train_x))

    try:
        hours = float(input("Study hours per week: "))
        practice = float(input("Practice hours per week: "))
    except ValueError:
        print("  Please enter numbers.")
        return

    label = ml.knn_classify(train_x, train_y, (hours, practice), k=3)
    print("k-NN (k=3) prediction: %s" % label)


def tool_kmeans():
    print("\nClustering the sample points with k-means (k=3).")
    try:
        _, points, _ = ml.load_csv("data/clusters.csv", label_last=False)
    except IOError as e:
        print("  could not read the data file: %s" % e)
        return

    centroids, labels, iterations, inertia = ml.kmeans(points, k=3)
    print("Converged after %d iteration(s); inertia = %.2f\n" %
          (iterations, inertia))
    for j, centroid in enumerate(centroids):
        members = [points[i] for i in range(len(points)) if labels[i] == j]
        print("Cluster %d: centroid (%.2f, %.2f), %d point(s)" %
              (j + 1, centroid[0], centroid[1], len(members)))
        for p in members:
            print("    (%.1f, %.1f)" % (p[0], p[1]))


def main():
    print("==== AI TOOLKIT ====")
    while True:
        print("\n---- MENU ----")
        print(" 1. Solve a maze (BFS, DFS, IDS, A*)")
        print(" 2. k-NN: predict a student's result")
        print(" 3. k-means: cluster the sample points")
        print(" 0. Exit")
        choice = input("Enter choice: ").strip()
        if choice == "1":
            tool_maze()
        elif choice == "2":
            tool_knn()
        elif choice == "3":
            tool_kmeans()
        elif choice == "0":
            print("Goodbye.")
            return
        else:
            print("Enter 0-3.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nInput ended. Exiting.")
