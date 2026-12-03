// Nonogram solver — my own implementation, written for make.fun's
// "Build the best nonogram solver, 2 December 2026" bounty.
//
// Approach: exact line solving by forward/backward dynamic programming,
// propagated to a fixed point over rows and columns, plus depth-first
// search over the cells of the most constrained line when propagation
// stalls. Fully deterministic: the search is cut off by a count of line
// solves (work), never by the wall clock, so two runs write identical
// bytes. Plain JavaScript in a .ts file (erasable syntax only), Node
// standard library only, nothing installed.
//
// A grid cell is 0 = unknown, 1 = filled, 2 = empty. Clues are arrays
// of block lengths, one per row (top to bottom) and per column
// (left to right); an empty line's clue is [].
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// v8 (final candidate): v1 + full probing (singleton consistency) + tier
// budgets. Own implementation, written in this session.
//
// Probing: when propagation stalls, try both values of a cell with
// propagation; when one value contradicts, the other is forced. At the
// root, EVERY unknown cell is probed, highest priority first (priority =
// solved neighbours, edges counting as solved, + row/column solution
// rates), up to 3 passes; at DFS depth <= 2 the most-constrained line's
// cells are probed. Cf. the probing phase of the nonogrid solver,
// singleton arc consistency (SAC) in the CSP literature on nonograms,
// and the "fully probing" (FP) methods of Wu et al., "An efficient
// approach to solving nonograms" (IEEE TCIAIG 2013) — see RESULTS.md.
// All trial work is counted in the work budget, so cut-offs stay
// deterministic; no clock is read anywhere.
const PROBE = 3;

// ---------------------------------------------------------------------------
// Line solver
//
// solveLine(line, clue, out): every placement of the clue's blocks that
// agrees with the line's known cells is considered. A cell is written
// FILLED when every placement fills it, EMPTY when every placement leaves
// it empty, UNKNOWN when placements disagree. Returns false when no
// placement fits (a contradiction), true otherwise.
//
// Two tables drive it. fwd[j][i] says blocks 0..j-1 fit inside the prefix
// [0, i); bwd[j][i] says blocks j..k-1 fit inside the suffix [i, L).
// A cell can be empty when some split of the blocks fits around it; it
// can be filled when some block covers it with fitting blocks on both
// sides. Prefix counts of EMPTY and FILLED cells make the range tests
// O(1), so one line costs O(k * L).
// ---------------------------------------------------------------------------
// Scratch buffers for the line solver, allocated once and reused: a line
// solve used to allocate four fresh typed arrays per call, which dominated
// its cost. Lines are at most 70 cells here, but the buffers allow 128.
const SCRATCH = {
  emptyBefore: new Int32Array(129),
  filledBefore: new Int32Array(129),
  fwd: new Uint8Array(64 * 129),
  bwd: new Uint8Array(64 * 129),
  canEmpty: new Uint8Array(128),
  fillMark: new Int32Array(129),
};

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = SCRATCH;
  // The DP only writes fwd[j][i] for i >= 1 (j >= 1) and bwd[j][i] for
  // i < L (j < k); the boundary cells fwd[j][0] and bwd[j][L] must be 0,
  // so they are set explicitly on every call — stale 1s from an earlier
  // line would otherwise invent placements that do not exist. (Zeroing
  // the whole reused tables each call cost more than the DP itself.)
  const W0 = L + 1;
  for (let j = 1; j <= k; j++) fwd[j * W0] = 0;
  for (let j = 0; j < k; j++) bwd[j * W0 + L] = 0;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }

  // fwd[j * (L + 1) + i]: blocks 0..j-1 fit in [0, i).
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] > 0 ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  // bwd[j * (L + 1) + i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W + i] = filledBefore[L] - filledBefore[i] > 0 ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }

  // canEmpty[c]: some split of the blocks fits around an empty cell c.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // canFilled via a difference array: for each block and each start that
  // fits with fitting blocks on both sides, mark its whole span at once.
  // This keeps the whole line solve O(k * L) instead of O(k * L^2).
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] > 0) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (line[c] !== UNKNOWN) {
      out[c] = line[c];
      continue;
    }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Propagation
//
// propagate(puzzle, grid, work, budget, dirtyRows, dirtyCols) runs the line
// solver over dirty rows and columns until nothing changes. A changed cell
// dirties its crossing line. work counts line solves; when it passes the
// budget the run stops with status 'over' (deterministic cut-off, so the
// caller still writes a well-formed answer). Returns 'solved' when no
// unknown cell is left and every line still fits, 'stuck' when the fixed
// point leaves unknowns, 'contradiction' when some line has no placement,
// 'over' when the work budget is spent.
// ---------------------------------------------------------------------------
function propagate(puzzle, grid, counts, work, budget, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!dirtyRows[y]) continue;
      dirtyRows[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'over';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          counts.rows[y]--;
          counts.cols[x]--;
          dirtyCols[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!dirtyCols[x]) continue;
      dirtyCols[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'over';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          counts.rows[y]--;
          counts.cols[x]--;
          dirtyRows[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Search
//
// Depth-first search over propagated grids. The branch cell is the first
// unknown cell of the row or column with the fewest unknown cells left:
// the most constrained line, so each branch decides the most. FILLED is
// tried before EMPTY (fixed order, deterministic). A node is a copy of its
// parent's propagated grid with one cell set; propagation runs from the
// two dirty lines only. The search stops at the first solution, or when
// the work budget is spent ('over'), or when the tree is exhausted.
// ---------------------------------------------------------------------------
function branchCell(puzzle, grid, counts) {
  const { width: W, height: H } = puzzle;
  let bestRow = -1;
  let bestRowN = Infinity;
  for (let y = 0; y < H; y++) {
    const n = counts.rows[y];
    if (n > 0 && n < bestRowN) {
      bestRowN = n;
      bestRow = y;
    }
  }
  let bestCol = -1;
  let bestColN = Infinity;
  for (let x = 0; x < W; x++) {
    const n = counts.cols[x];
    if (n > 0 && n < bestColN) {
      bestColN = n;
      bestCol = x;
    }
  }
  if (bestRow < 0) return -1;
  if (bestColN < bestRowN) {
    for (let y = 0; y < H; y++) if (grid[y * W + bestCol] === UNKNOWN) return y * W + bestCol;
  }
  for (let x = 0; x < W; x++) if (grid[bestRow * W + x] === UNKNOWN) return bestRow * W + x;
  return -1;
}

function mostConstrainedLine(puzzle, counts) {
  const { width: W, height: H } = puzzle;
  let bestRow = -1;
  let bestRowN = Infinity;
  for (let y = 0; y < H; y++) {
    const n = counts.rows[y];
    if (n > 0 && n < bestRowN) {
      bestRowN = n;
      bestRow = y;
    }
  }
  let bestCol = -1;
  let bestColN = Infinity;
  for (let x = 0; x < W; x++) {
    const n = counts.cols[x];
    if (n > 0 && n < bestColN) {
      bestColN = n;
      bestCol = x;
    }
  }
  if (bestRow < 0) return null;
  if (bestColN < bestRowN) return { isCol: true, idx: bestCol };
  return { isCol: false, idx: bestRow };
}

// probe(puzzle, grid, counts, work, budget): singleton-consistency
// inference on the most-constrained line. For each unknown cell of that
// line, try FILLED and EMPTY on a copied grid with propagation; when one
// value contradicts, the other is forced in the real grid. Scans repeat
// until a full scan forces nothing. Returns { status, grid? }: 'solved'
// (with grid) when a trial or the forced propagation solves it,
// 'contradiction' when the grid itself has no solution, 'over' when the
// shared work budget is spent, 'stuck' otherwise. All trial work is
// counted in work.n, so the cut-off stays deterministic.
function probe(puzzle, grid, counts, work, budget, full) {
  const { width: W, height: H } = puzzle;
  const maxPasses = full ? 3 : Infinity;
  let pass = 0;
  for (;;) {
    if (++pass > maxPasses) return { status: 'stuck' };
    let cells;
    if (full) {
      // Every unknown cell, priority order: solved neighbours (edges count
      // as solved) + row solution rate + column solution rate, descending;
      // ties keep row-major order (deterministic).
      cells = [];
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] !== UNKNOWN) continue;
          let n = 0;
          n += y === 0 || grid[(y - 1) * W + x] !== UNKNOWN ? 1 : 0;
          n += y === H - 1 || grid[(y + 1) * W + x] !== UNKNOWN ? 1 : 0;
          n += x === 0 || grid[y * W + x - 1] !== UNKNOWN ? 1 : 0;
          n += x === W - 1 || grid[y * W + x + 1] !== UNKNOWN ? 1 : 0;
          const p = n + (W - counts.rows[y]) / W + (H - counts.cols[x]) / H;
          cells.push({ cell: y * W + x, p });
        }
      }
      cells.sort((a, b) => b.p - a.p || a.cell - b.cell);
      cells = cells.map((o) => o.cell);
      if (cells.length === 0) return { status: 'solved', grid };
    } else {
      const line = mostConstrainedLine(puzzle, counts);
      if (!line) return { status: 'solved', grid };
      cells = [];
      if (line.isCol) {
        for (let y = 0; y < H; y++) if (grid[y * W + line.idx] === UNKNOWN) cells.push(y * W + line.idx);
      } else {
        for (let x = 0; x < W; x++) if (grid[line.idx * W + x] === UNKNOWN) cells.push(line.idx * W + x);
      }
    }
    let forcedAny = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      let contradicted = null;
      let solvedGrid = null;
      for (const value of [FILLED, EMPTY]) {
        const tg = grid.slice();
        const tc = { rows: counts.rows.slice(), cols: counts.cols.slice() };
        tg[cell] = value;
        tc.rows[y]--;
        tc.cols[x]--;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const st = propagate(puzzle, tg, tc, work, budget, dr, dc);
        if (st === 'over') return { status: 'over' };
        if (st === 'solved') {
          solvedGrid = tg;
          break;
        }
        if (st === 'contradiction') {
          if (contradicted !== null) return { status: 'contradiction' };
          contradicted = value;
        }
      }
      if (solvedGrid) return { status: 'solved', grid: solvedGrid };
      if (contradicted !== null) {
        const forced = contradicted === FILLED ? EMPTY : FILLED;
        grid[cell] = forced;
        counts.rows[y]--;
        counts.cols[x]--;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[y] = 1;
        dc[x] = 1;
        const st = propagate(puzzle, grid, counts, work, budget, dr, dc);
        if (st === 'solved') return { status: 'solved', grid };
        if (st === 'contradiction') return { status: 'contradiction' };
        if (st === 'over') return { status: 'over' };
        forcedAny = true;
      }
    }
    if (!forcedAny) return { status: 'stuck' };
  }
}

function search(puzzle, budget) {
  const { width: W, height: H } = puzzle;
  const work = { n: 0 };
  const start = new Int8Array(W * H);
  const startCounts = { rows: new Uint16Array(H).fill(W), cols: new Uint16Array(W).fill(H) };
  const dirtyRows = new Uint8Array(H).fill(1);
  const dirtyCols = new Uint8Array(W).fill(1);
  const first = propagate(puzzle, start, startCounts, work, budget, dirtyRows, dirtyCols);
  if (first === 'solved') return { grid: start, work: work.n, status: 'solved' };
  if (first !== 'stuck') return { grid: start, work: work.n, status: first };
  if (PROBE >= 1) {
    const pr = probe(puzzle, start, startCounts, work, budget, PROBE >= 3);
    if (pr.status === 'solved') return { grid: pr.grid, work: work.n, status: 'solved' };
    if (pr.status === 'over') return { grid: start, work: work.n, status: 'over', over: true };
    if (pr.status === 'contradiction') return { grid: start, work: work.n, status: 'contradiction' };
  }

  // Iterative DFS with an explicit stack, so deep trees cannot overflow
  // the call stack. Each frame holds its grid, its unknown-cell counts
  // per line, its branch cell and which value to try next.
  const stack = [{ grid: start, counts: startCounts, cell: branchCell(puzzle, start, startCounts), tried: 0 }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (frame.tried >= 2) {
      stack.pop();
      continue;
    }
    const value = frame.tried === 0 ? FILLED : EMPTY;
    frame.tried++;
    const g = frame.grid.slice();
    const c = { rows: frame.counts.rows.slice(), cols: frame.counts.cols.slice() };
    g[frame.cell] = value;
    c.rows[(frame.cell / W) | 0]--;
    c.cols[frame.cell % W]--;
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(frame.cell / W) | 0] = 1;
    dc[frame.cell % W] = 1;
    const status = propagate(puzzle, g, c, work, budget, dr, dc);
    if (status === 'solved') return { grid: g, work: work.n, status: 'solved' };
    if (status === 'over') return { grid: g, work: work.n, status: 'over', over: true };
    if (status === 'stuck') {
      if (PROBE >= 2 && stack.length <= 2) {
        const pr = probe(puzzle, g, c, work, budget);
        if (pr.status === 'solved') return { grid: pr.grid, work: work.n, status: 'solved' };
        if (pr.status === 'over') return { grid: g, work: work.n, status: 'over', over: true };
        if (pr.status === 'contradiction') continue;
      }
      stack.push({ grid: g, counts: c, cell: branchCell(puzzle, g, c), tried: 0 });
    }
    // 'contradiction' just discards this branch and tries the next value.
  }
  return { grid: start, work: work.n, status: 'exhausted' };
}

// ---------------------------------------------------------------------------
// Input / output
//
// puzzle.txt: "<width> <height>", then one line of block lengths a row,
// top to bottom, then one a column, left to right; an empty line's clue
// is "0". solution.txt: one line a row, '#' filled and '.' anything else.
//
// Work budget per puzzle scales with its area, so a hard puzzle cannot eat
// the set's whole 60-second wall: the budget is counted in line solves,
// which is what makes the run deterministic.
// ---------------------------------------------------------------------------
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  // Work budget per puzzle, counted in line solves. The whole set must
  // finish far inside the 60 s wall (the grading sandbox is slower than
  // this machine). Tier-aware: puzzles up to 3000 cells (the 40-50 tier
  // and below) get 5x the base budget; larger ones get 1x. The 60-70
  // tier fails even at 3x, so its budget is better spent on the swing
  // tier — and a run past the 60 s wall scores nothing, so total time is
  // the binding constraint, not work. A puzzle that cannot be solved
  // inside its budget still gets a well-formed answer, so it costs
  // points, never the run.
  const area = puzzle.width * puzzle.height;
  const mult = area <= 3000 ? 5 : 1;
  const budget = (12000 + 18 * area) * mult;
  const { grid } = search(puzzle, budget);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
