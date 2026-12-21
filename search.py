"""Maze solving with classic AI search algorithms.

BFS, DFS, iterative deepening (IDS), and A* on ASCII grids.
A maze is a list of rows; '#' is a wall, 'S' the start, 'G' the goal,
and anything else is walkable. Every solver returns
(path_or_None, explored_set); the path is a list of (row, col) cells
including start and goal.

Part of my BIT Semester IV AI coursework (BIT252).
"""

import heapq


def read_maze(text):
    """Parses maze text into (grid, start, goal)."""
    grid = [list(line) for line in text.splitlines() if line.strip()]
    start = None
    goal = None
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell == "S":
                start = (r, c)
            elif cell == "G":
                goal = (r, c)
    if start is None or goal is None:
        raise ValueError("the maze must contain an S and a G")
    return grid, start, goal


def neighbors(grid, cell):
    """Yields the walkable neighbours of a cell in up/down/left/right order."""
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < len(grid) and 0 <= nc < len(grid[nr]) \
                and grid[nr][nc] != "#":
            yield (nr, nc)


def _reconstruct(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def bfs(grid, start, goal):
    """Breadth-first search: shortest path by number of steps."""
    frontier = [start]
    came_from = {}
    explored = set()
    while frontier:
        current = frontier.pop(0)
        if current in explored:
            continue
        explored.add(current)
        if current == goal:
            return _reconstruct(came_from, current), explored
        for nb in neighbors(grid, current):
            if nb not in explored and nb not in came_from:
                came_from[nb] = current
                frontier.append(nb)
    return None, explored


def dfs(grid, start, goal):
    """Depth-first search: finds a path, not necessarily the shortest."""
    frontier = [start]
    came_from = {}
    explored = set()
    while frontier:
        current = frontier.pop()
        if current in explored:
            continue
        explored.add(current)
        if current == goal:
            return _reconstruct(came_from, current), explored
        for nb in neighbors(grid, current):
            if nb not in explored and nb not in came_from:
                came_from[nb] = current
                frontier.append(nb)
    return None, explored


def ids(grid, start, goal, max_depth=1000):
    """Iterative deepening: depth-limited DFS with a growing limit.

    Returns the shortest path; the explored set accumulates across the
    depth iterations, so its size is larger than BFS by design.
    """
    total = set()
    for limit in range(max_depth + 1):
        frontier = [(start, [start])]
        explored = set()
        while frontier:
            current, path = frontier.pop()
            explored.add(current)
            if current == goal:
                total.update(explored)
                return path, total
            if len(path) - 1 >= limit:
                continue
            for nb in neighbors(grid, current):
                if nb not in path:
                    frontier.append((nb, path + [nb]))
        total.update(explored)
    return None, total


def astar(grid, start, goal):
    """A* search with the Manhattan-distance heuristic."""
    def h(cell):
        return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])

    frontier = [(h(start), 0, start)]
    came_from = {}
    g_score = {start: 0}
    explored = set()
    while frontier:
        _, g, current = heapq.heappop(frontier)
        if current in explored:
            continue
        explored.add(current)
        if current == goal:
            return _reconstruct(came_from, current), explored
        for nb in neighbors(grid, current):
            new_g = g + 1
            if nb not in g_score or new_g < g_score[nb]:
                g_score[nb] = new_g
                came_from[nb] = current
                heapq.heappush(frontier, (new_g + h(nb), new_g, nb))
    return None, explored


def render(grid, path, explored=None):
    """Returns the maze as text, marking the path with '*' and (optionally)
    explored cells with 'o'."""
    out = [row[:] for row in grid]
    if explored:
        for r, c in explored:
            if out[r][c] == ".":
                out[r][c] = "o"
    if path:
        for r, c in path:
            if out[r][c] == "." or out[r][c] == "o":
                out[r][c] = "*"
    return "\n".join("".join(row) for row in out)
