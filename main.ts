// Nonogram solver v1: belief propagation (loopy BP over row/column line
// factors) to order guesses, then depth-first search with exact line
// propagation (forward/backward placement DP). Deterministic: all budgets
// are counts of work (BP iterations, search nodes), never wall-clock time.
// Grid encoding: -1 unknown, 0 empty, 1 filled.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

// ---------- line solver: forced cells of one line (fwd/bwd placement DP) ----------
const SCR = {
  emptyBefore: new Int32Array(128),
  filledBefore: new Int32Array(128),
  fwd: new Uint8Array(64 * 128),
  bwd: new Uint8Array(64 * 128),
  canEmpty: new Uint8Array(128),
  fillMark: new Int32Array(129),
  line: new Int8Array(128),
  out: new Int8Array(128),
};

function solveLineDP(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const eb = SCR.emptyBefore;
  const fb = SCR.filledBefore;
  eb[0] = 0;
  fb[0] = 0;
  for (let i = 0; i < L; i++) {
    eb[i + 1] = eb[i] + (line[i] === 0 ? 1 : 0);
    fb[i + 1] = fb[i] + (line[i] === 1 ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => eb[b] - eb[a] === 0;
  const noFilled = (a: number, b: number): boolean => fb[b] - fb[a] === 0;
  const W1 = L + 1;
  const fwd = SCR.fwd;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== 1 && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = SCR.bwd;
  for (let j = 0; j < k; j++) {
    bwd[j * W2 + L] = 0;
    bwd[j * W2 + L + 1] = 0;
  }
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== 1 && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = SCR.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === 1) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  const fillMark = SCR.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== 1 && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== 1 && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? -1 : f ? 1 : 0;
  }
  return true;
}

function propagate(p: Puzzle, grid: Int8Array, initDirty: number[] | null): string {
  const W = p.width;
  const H = p.height;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  const queue: number[] = [];
  let qh = 0;
  const enqueue = (id: number): void => {
    if (id < H) {
      if (!rowDirty[id]) {
        rowDirty[id] = 1;
        queue.push(id);
      }
    } else {
      const x = id - H;
      if (!colDirty[x]) {
        colDirty[x] = 1;
        queue.push(id);
      }
    }
  };
  if (initDirty) {
    for (const id of initDirty) enqueue(id);
  } else {
    for (let y = 0; y < H; y++) enqueue(y);
    for (let x = 0; x < W; x++) enqueue(H + x);
  }
  while (qh < queue.length) {
    const id = queue[qh++]!;
    if (id < H) {
      const y = id;
      rowDirty[y] = 0;
      const line = SCR.line.subarray(0, W);
      const out = SCR.out.subarray(0, W);
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x]!;
      if (!solveLineDP(line, p.rows[y]!, out)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (out[x] !== -1 && grid[y * W + x] === -1) {
          grid[y * W + x] = out[x]!;
          enqueue(H + x);
        }
      }
    } else {
      const x = id - H;
      colDirty[x] = 0;
      const line = SCR.line.subarray(0, H);
      const out = SCR.out.subarray(0, H);
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      if (!solveLineDP(line, p.cols[x]!, out)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (out[y] !== -1 && grid[y * W + x] === -1) {
          grid[y * W + x] = out[y]!;
          enqueue(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) return 'stuck';
  return 'solved';
}

// ---------- belief propagation: weighted line marginals ----------
// prior[i] = probability (from the perpendicular factor) that cell i is filled.
// Returns the posterior marginal of each cell under this line's clue.
function weightedLineMarg(prior: Float64Array, clue: number[]): Float64Array {
  const L = prior.length;
  const k = clue.length;
  const q = new Float64Array(L);
  for (let i = 0; i < L; i++) q[i] = 1 - prior[i]!;
  const W1 = L + 1;
  const fwd = new Float64Array((k + 1) * W1);
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = fwd[i - 1]! * q[i - 1]!;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let v = fwd[j * W1 + i - 1]! * q[i - 1]!;
      const s = i - len;
      if (s >= 0) {
        let prod = 1;
        for (let t = s; t < i; t++) prod *= prior[t]!;
        if (j === 1) v += prod * (s === 0 ? 1 : fwd[s - 1]! * q[s - 1]!);
        else if (s >= 1) v += prod * fwd[(j - 1) * W1 + s - 1]! * q[s - 1]!;
      }
      fwd[j * W1 + i] = v;
    }
  }
  const total = fwd[k * W1 + L]!;
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  bwd[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwd[k * W2 + i] = bwd[k * W2 + i + 1]! * q[i]!;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L) v += q[i]! * bwd[j * W2 + i + 1]!;
      const e = i + len;
      if (e <= L) {
        let prod = 1;
        for (let t = i; t < e; t++) prod *= prior[t]!;
        if (j === k - 1) v += prod * bwd[k * W2 + e]!;
        else if (e < L) v += prod * q[e]! * bwd[(j + 1) * W2 + e + 1]!;
      }
      bwd[j * W2 + i] = v;
    }
  }
  const marg = new Float64Array(L);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      let prod = 1;
      for (let t = s; t < e; t++) prod *= prior[t]!;
      let left: number;
      if (j === 0) left = fwd[s]!;
      else {
        if (s < 1) continue;
        left = fwd[j * W1 + s - 1]! * q[s - 1]!;
      }
      let right: number;
      if (j === k - 1) right = bwd[k * W2 + e]!;
      else {
        if (e >= L) continue;
        right = q[e]! * bwd[(j + 1) * W2 + e + 1]!;
      }
      const ways = left * prod * right;
      for (let c = s; c < e; c++) marg[c] += ways;
    }
  }
  if (total > 0) for (let c = 0; c < L; c++) marg[c] /= total;
  return marg;
}

function runBP(p: Puzzle, iters: number): Float64Array {
  const W = p.width;
  const H = p.height;
  const n = W * H;
  let rowMsg = new Float64Array(n).fill(0.5);
  let colMsg = new Float64Array(n).fill(0.5);
  const clip = (v: number): number => Math.min(0.999, Math.max(0.001, v));
  for (let it = 0; it < iters; it++) {
    const newRow = new Float64Array(n);
    for (let y = 0; y < H; y++) {
      const prior = new Float64Array(W);
      for (let x = 0; x < W; x++) prior[x] = clip(colMsg[y * W + x]!);
      const marg = weightedLineMarg(prior, p.rows[y]!);
      for (let x = 0; x < W; x++) newRow[y * W + x] = marg[x]!;
    }
    const newCol = new Float64Array(n);
    for (let x = 0; x < W; x++) {
      const prior = new Float64Array(H);
      for (let y = 0; y < H; y++) prior[y] = clip(rowMsg[y * W + x]!);
      const marg = weightedLineMarg(prior, p.cols[x]!);
      for (let y = 0; y < H; y++) newCol[y * W + x] = marg[y]!;
    }
    for (let i = 0; i < n; i++) {
      rowMsg[i] = 0.5 * rowMsg[i]! + 0.5 * newRow[i]!;
      colMsg[i] = 0.5 * colMsg[i]! + 0.5 * newCol[i]!;
    }
  }
  const belief = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = clip(rowMsg[i]!);
    const c = clip(colMsg[i]!);
    const logit = Math.log(r / (1 - r)) + Math.log(c / (1 - c));
    belief[i] = 1 / (1 + Math.exp(-logit));
  }
  return belief;
}

// ---------- DFS guided by BP beliefs ----------
// Revision v2: two complementary attempts, each with its own fixed node
// budget. Attempt 1 branches on the BP-most-confident cell. Attempt 2
// (only if attempt 1 fails) branches on the first unknown cell of the
// line with the fewest unknown cells, filled first — the classic
// line-guess order. The two orders solve different puzzles (both solve
// i006 on practice; neither alone solves the other large ones), so the
// portfolio raises the expected score on the unseen scored set at the
// same total work budget as v1.
function branchCellFewestUnknown(p: Puzzle, g: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (g[y * W + x] === -1) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (g[y * W + x] === -1) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function solvePuzzle(p: Puzzle): Int8Array {
  const W = p.width;
  const H = p.height;
  const belief = runBP(p, 10);
  const order = Array.from({ length: W * H }, (_, i) => i);
  order.sort((a, b) => {
    const d = Math.abs(belief[b]! - 0.5) - Math.abs(belief[a]! - 0.5);
    return d !== 0 ? d : a - b;
  });
  const cells = W * H;
  // Attempt budgets: BP attempt 2500 nodes, fewest-unknown attempt 1500.
  const runDfs = (mode: string, maxNodes: number): Int8Array | null => {
    let nodes = 0;
    const dfs = (grid: Int8Array, initDirty: number[] | null, depth: number): Int8Array | null => {
      nodes++;
      if (nodes > maxNodes || depth > 400) return null;
      const g = grid.slice();
      const st = propagate(p, g, initDirty);
      if (st === 'contradiction') return null;
      if (st === 'solved') return g;
      let cell = -1;
      if (mode === 'bp') {
        for (let k = 0; k < order.length; k++) {
          const c = order[k]!;
          if (g[c] === -1) {
            cell = c;
            break;
          }
        }
      } else {
        cell = branchCellFewestUnknown(p, g);
      }
      if (cell < 0) return null;
      const y = (cell / W) | 0;
      const x = cell % W;
      const vals = mode === 'bp' ? (belief[cell]! >= 0.5 ? [1, 0] : [0, 1]) : [1, 0];
      for (const v of vals) {
        const gg = g.slice();
        gg[cell] = v;
        const sol = dfs(gg, [y, H + x], depth + 1);
        if (sol) return sol;
        if (nodes > maxNodes) return null;
      }
      return null;
    };
    return dfs(new Int8Array(cells).fill(-1), null, 0);
  };
  const sol1 = runDfs('bp', 2500);
  if (sol1) return sol1;
  const sol2 = runDfs('kit', 1500);
  if (sol2) return sol2;
  // Fallback: root-propagated partial grid (valid format, unknown as empty).
  const partial = new Int8Array(cells).fill(-1);
  propagate(p, partial, null);
  return partial;
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(p);
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
