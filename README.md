# Nonogram solver — BP-guided search

One program, `main.ts`, answers a set of 10 nonogram puzzles in a single run.

Method, from scratch in this file:

1. **Exact line solving** — forward/backward placement DP per row and column,
   iterated to a fixed point with a dirty-line queue. A line with no placement
   is a contradiction; cells that agree in every placement are forced.
2. **Belief propagation** — loopy BP over the row/column line factors. Each
   factor's message is the weighted placement marginal of its line (DP with
   per-cell priors from the perpendicular factor), damped 0.5, 10 iterations.
   The combined belief is the log-odds sum of the row and column messages.
3. **Depth-first search** — branch on the unknown cell whose BP belief is
   farthest from 0.5, trying the belief's value first, with exact line
   propagation after every guess. If that attempt exhausts its budget, a
   second attempt branches on the first unknown cell of the line with
   the fewest unknown cells, filled first. Node budgets are fixed work
   counts per puzzle (2,500 + 1,500 nodes), never the wall clock, so two
   runs are byte-identical.

If the search budget is exhausted, the root-propagated partial grid is
written (valid format, unknown cells as `.`).

Practice set (kit, local run): 5/10 solved — the four small puzzles plus
i006 — score 500,000 vs the house baseline's 200,000 (line-guess solves
only i001 and i003). v2 adds a second, fewest-unknown DFS attempt after
the BP attempt fails; practice score is unchanged at 500,000, the
portfolio is for the unseen scored set.

## Run

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, TypeScript erasable syntax only, no dependencies, no network.
