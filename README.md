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
   propagation after every guess. Node budget is a fixed work count per
   puzzle (3,000–4,000 nodes), never the wall clock, so two runs are
   byte-identical.

If the search budget is exhausted, the root-propagated partial grid is
written (valid format, unknown cells as `.`).

Practice set (kit, local run): 5/10 solved — the four small puzzles plus
i006 — score 500,000 vs the house baseline's 400,000 (line-guess solves
only the four small ones).

## Run

```
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Node 22, TypeScript erasable syntax only, no dependencies, no network.
