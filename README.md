# Dynamic Pathfinding Agent

AI2002 – Assignment #2 | Informed Search with Dynamic Obstacles

## Features

| Feature | Detail |
|---|---|
| Algorithms | A\* Search, Greedy Best-First Search (GBFS) |
| Heuristics | Manhattan Distance, Euclidean Distance |
| Dynamic Obstacles | Randomly spawned while agent moves; auto re-plans if path blocked |
| Interactive Editor | Left-click drag to place/erase walls; set custom Start & Goal |
| Visualisation | Frontier (yellow), Visited (blue-purple), Path (green), Agent (pink) |
| Metrics Dashboard | Nodes visited, path cost, execution time (ms), re-plan count |

## Requirements

- Python 3.9+
- pygame 2.x  (Tkinter is bundled with Python)

## Installation

```bash
pip install -r requirements.txt
```

## Running

```bash
python main.py
```

A settings dialog opens first – configure grid size, obstacle density, algorithm, and heuristic, then click **Launch**.

## Controls

| Input | Action |
|---|---|
| `Space` | Start Search |
| `Enter` | Run / Pause Agent |
| `R` | Generate Random Map |
| `C` | Clear Map |
| `D` | Toggle Dynamic Mode |
| `Tab` | Switch Algorithm (A* ↔ GBFS) |
| Left-click drag | Place / erase wall (depends on current placing mode) |
| Panel buttons | All of the above + set Start/Goal cells |

## Algorithm Notes

### A\* Search
- Evaluation: **f(n) = g(n) + h(n)**
- `g(n)` = cost from start to n; `h(n)` = heuristic estimate
- Guarantees optimal path when heuristic is admissible (both Manhattan & Euclidean are admissible on a unit-cost grid)

### Greedy Best-First Search (GBFS)
- Evaluation: **f(n) = h(n)** (ignores path cost)
- Faster in practice but **not guaranteed optimal**
- May fail in mazes where the greedy direction is blocked

### Heuristics
- **Manhattan**: $D = |x_1 - x_2| + |y_1 - y_2|$ — optimal for 4-connected grids
- **Euclidean**: $D = \sqrt{(x_1-x_2)^2 + (y_1-y_2)^2}$ — admissible but less informed on grid

## Dynamic Re-planning Efficiency

When a new obstacle spawns:
1. Check if the obstacle cell lies on the **remaining** planned path.
2. If **yes** → re-run the chosen algorithm from the agent's current position.
3. If **no** → continue without interruption (no wasted computation).
