# AI Toolkit (Python)

Search and machine learning from scratch — the core topics of my
Semester IV AI coursework (BIT252, BIT programme, Tribhuvan University)
— in pure Python with **no third-party libraries**.

## Inside

**1. Search (maze solving)** — `search.py`
- Breadth-first search (shortest path by steps)
- Depth-first search (finds a path)
- Iterative deepening (shortest path, memory-light; explored count is
  cumulative across depth iterations)
- A* with the Manhattan-distance heuristic
- Any ASCII maze with `S` and `G` (`#` = wall); render with `*` for the
  path and `o` for explored cells

**2. k-NN classification** — `ml.py`
- Euclidean distance, majority vote, deterministic alphabetical
  tie-breaking
- Demo: predicts a student's pass/fail result from study and practice
  hours

**3. k-means clustering** — `ml.py`
- Lloyd's algorithm, deterministic evenly-spread initialization,
  iteration count and inertia reported

## Run

    python3 main.py           # menu: maze / k-NN / k-means
    python3 test_ai.py        # assertion suite

## Example (from the maze tool, on the shipped sample maze)

    Algorithm  Path length   Nodes explored
    BFS        91            103
    DFS        99            99
    IDS        91            103
    A*         91            100

    A* search map ('*' = path, 'o' = explored):
    #####################
    #S*****************o#
    ##################*o#
    #o*****************o#
    #o*##################
    ...

BFS, IDS, and A* agree on the shortest path; DFS finds a valid but
longer route on this maze, and A* explores slightly fewer cells than
BFS thanks to its Manhattan-distance heuristic.

## Test highlights

- BFS, IDS, and A* agree on the shortest path length; every solver's
  steps are verified adjacent and wall-free; DFS is allowed to be longer
- A blocked maze correctly returns "no path" for every solver
- k-NN tie-breaking is deterministic; k-means recovers three
  well-separated clusters exactly and survives k > cluster count

## Code layout

- `search.py` — BFS, DFS, IDS, A*, maze parsing and rendering
- `ml.py` — Euclidean distance, CSV loader, k-NN, k-means
- `main.py` — menu
- `data/` — sample maze, labeled student data, 3-blob clustering data
