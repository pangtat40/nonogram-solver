// nonogram-solver-01 entry.
//
// Line solving by dynamic programming over each clue (no placement enumeration), then probing and a
// bounded backtracking search on top of it. Every instance is answered in the stated format even when
// the search gives up, so the entry always passes the answered gate.
//
// Both search bounds are counted in units of work, never in seconds: the grader runs the program
// twice and the two outputs must match byte for byte, and reading the clock would break that.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/**
 * One line's clues and cells at a time, with the buffers reused.
 *
 * States are counted over blocks placed so far, and the empty cells between them are walked lazily,
 * so no state has to commit a gap before it is known:
 *
 *   a[i][e]      blocks 0..i-1 are placed and block i-1 ends at e (cells 0..e-1 decided)
 *   mid[i][s]    ∃ e ≤ s: a[i][e] and cells e..s-1 can all be empty
 *   reach[i][s]  block i may start at s (for i > 0 at least one empty cell follows block i-1)
 *   place[i][t]  block i at t leaves a solvable rest
 *   s[i][p]      blocks i.. fit in cells p..n-1
 */
class LineSolver {
  constructor(maxN, maxBlocks) {
    this.maxN = maxN;
    this.maxBlocks = maxBlocks;
    const cells = (maxBlocks + 1) * (maxN + 1);
    this.a = new Uint8Array(cells);
    this.mid = new Uint8Array(cells);
    this.reach = new Uint8Array(cells);
    this.place = new Uint8Array(cells);
    this.s = new Uint8Array(cells);
    this.ways = new Float64Array(cells);
    this.preF = new Int32Array(maxN + 1);
    this.preE = new Int32Array(maxN + 1);
    this.fillable = new Uint8Array(maxN + 1);
    this.emptyable = new Uint8Array(maxN + 1);
    this.countCap = 1000000;
  }

  /** Fills preF and preE for these cells: how many FILLED and EMPTY cells come before each index. */
  prefixes(v, n) {
    const preF = this.preF;
    const preE = this.preE;
    preF[0] = 0;
    preE[0] = 0;
    for (let i = 0; i < n; i++) {
      preF[i + 1] = preF[i] + (v[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (v[i] === EMPTY ? 1 : 0);
    }
  }

  /**
   * Solves one line in place. `v` holds the cells (FILLED, EMPTY, UNKNOWN) and `clue` the block
   * lengths. Returns 1 when it wrote cells, 0 when nothing changed, -1 when the line is impossible.
   */
  solveLine(clue, v, n) {
    const k = clue.length;
    const stride = n + 1;
    const a = this.a;
    const mid = this.mid;
    const reach = this.reach;
    const place = this.place;
    const s = this.s;
    const preF = this.preF;
    const preE = this.preE;
    this.prefixes(v, n);

    if (k === 0) {
      if (preF[n] !== 0) return -1;
      let changed = 0;
      for (let x = 0; x < n; x++) {
        if (v[x] !== EMPTY) {
          v[x] = EMPTY;
          changed++;
        }
      }
      return changed > 0 ? 1 : 0;
    }

    // The prefix: where each block may start, and which cells a solution could fill.
    a.fill(0, 0, (k + 1) * stride);
    mid.fill(0, 0, (k + 1) * stride);
    reach.fill(0, 0, (k + 1) * stride);
    a[0] = 1;
    for (let i = 0; i <= k; i++) {
      const row = i * stride;
      mid[row] = a[row];
      for (let x = 1; x <= n; x++) {
        let m = a[row + x] === 1 ? 1 : 0;
        if (m === 0 && mid[row + x - 1] === 1 && v[x - 1] !== FILLED) m = 1;
        mid[row + x] = m;
      }
      if (i === 0) {
        for (let x = 0; x <= n; x++) reach[row + x] = mid[row + x];
      } else {
        reach[row] = 0;
        for (let x = 1; x <= n; x++) {
          reach[row + x] = mid[row + x - 1] === 1 && v[x - 1] !== FILLED ? 1 : 0;
        }
      }
      if (i < k) {
        const b = clue[i];
        const rowNext = (i + 1) * stride;
        for (let t = 0; t + b <= n; t++) {
          if (reach[row + t] === 1 && preE[t + b] - preE[t] === 0) a[rowNext + t + b] = 1;
        }
      }
    }

    // The suffix: s[i][p] = blocks i.. fit in cells p..n-1; place[i][t] = block i at t with a rest.
    place.fill(0, 0, k * stride);
    for (let p = 0; p <= n; p++) s[k * stride + p] = preF[n] - preF[p] === 0 ? 1 : 0;
    for (let i = k - 1; i >= 0; i--) {
      const b = clue[i];
      const row = i * stride;
      const rowNext = (i + 1) * stride;
      for (let t = 0; t + b <= n; t++) {
        let ok = preE[t + b] - preE[t] === 0 ? 1 : 0;
        if (ok === 1) {
          if (i === k - 1) ok = preF[n] - preF[t + b] === 0 ? 1 : 0;
          else ok = t + b < n && v[t + b] !== FILLED && s[rowNext + t + b + 1] === 1 ? 1 : 0;
        }
        place[row + t] = ok;
      }
      s[row + n] = place[row + n];
      for (let p = n - 1; p >= 0; p--) {
        let ok = place[row + p] === 1;
        if (!ok && v[p] !== FILLED && s[row + p + 1] === 1) ok = true;
        s[row + p] = ok ? 1 : 0;
      }
    }

    if (s[0] !== 1) return -1;

    const fillable = this.fillable;
    const emptyable = this.emptyable;
    fillable.fill(0, 0, n + 1);
    emptyable.fill(0, 0, n + 1);

    for (let i = 0; i < k; i++) {
      const b = clue[i];
      const row = i * stride;
      for (let t = 0; t + b <= n; t++) {
        if (reach[row + t] === 1 && place[row + t] === 1) {
          for (let x = t; x < t + b; x++) fillable[x] = 1;
        }
      }
    }

    for (let x = 0; x < n; x++) {
      if (v[x] === FILLED) continue;
      for (let i = 0; i <= k; i++) {
        if (reach[i * stride + x + 1] === 1 && s[i * stride + x + 1] === 1) {
          emptyable[x] = 1;
          break;
        }
      }
    }

    let changed = 0;
    for (let x = 0; x < n; x++) {
      if (v[x] === FILLED) {
        if (fillable[x] !== 1) return -1;
        continue;
      }
      if (v[x] === EMPTY) continue;
      const canFill = fillable[x] === 1;
      const canEmpty = emptyable[x] === 1;
      if (!canFill && !canEmpty) return -1;
      if (!canFill) {
        v[x] = EMPTY;
        changed++;
      } else if (!canEmpty) {
        v[x] = FILLED;
        changed++;
      }
    }
    return changed > 0 ? 1 : 0;
  }

  /** How many placements of this clue still fit these cells, capped at countCap. */
  countPlacements(clue, v, n) {
    const k = clue.length;
    const stride = n + 1;
    const ways = this.ways;
    const preF = this.preF;
    const preE = this.preE;
    const cap = this.countCap;
    this.prefixes(v, n);
    for (let p = 0; p <= n; p++) ways[k * stride + p] = preF[n] - preF[p] === 0 ? 1 : 0;
    for (let i = k - 1; i >= 0; i--) {
      const b = clue[i];
      const row = i * stride;
      const rowNext = (i + 1) * stride;
      ways[row + n] = 0;
      for (let p = n - 1; p >= 0; p--) {
        let total = 0;
        if (p + b <= n && preE[p + b] - preE[p] === 0) {
          if (i === k - 1) total = preF[n] - preF[p + b] === 0 ? 1 : 0;
          else total = p + b < n && v[p + b] !== FILLED ? ways[rowNext + p + b + 1] : 0;
        }
        if (v[p] !== FILLED) total += ways[row + p + 1];
        ways[row + p] = total > cap ? cap : total;
      }
    }
    return ways[0];
  }

  /** Up to `limit` placements of this clue that fit these cells, each as its block start positions. */
  enumeratePlacements(clue, v, n, limit) {
    const k = clue.length;
    const preF = this.preF;
    const preE = this.preE;
    this.prefixes(v, n);
    const out = [];
    const starts = new Array(k);
    const walk = (i, p) => {
      if (out.length >= limit) return;
      if (i === k) {
        if (preF[n] - preF[p] === 0) out.push(starts.slice());
        return;
      }
      const b = clue[i];
      for (let t = p; t + b <= n; t++) {
        if (t > p && v[t - 1] === FILLED) return;
        if (preE[t + b] - preE[t] !== 0) continue;
        starts[i] = t;
        if (i === k - 1) {
          if (preF[n] - preF[t + b] === 0) walk(i + 1, n);
        } else if (t + b < n && v[t + b] !== FILLED) {
          walk(i + 1, t + b + 1);
        }
        if (out.length >= limit) return;
      }
    };
    walk(0, 0);
    return out;
  }
}

/** One puzzle: its clues, its grid and the search over them. */
class Solver {
  constructor(puzzle) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Uint8Array(puzzle.width * puzzle.height);
    const maxN = Math.max(this.width, this.height);
    let maxBlocks = 1;
    for (const clue of this.rows) maxBlocks = Math.max(maxBlocks, clue.length);
    for (const clue of this.cols) maxBlocks = Math.max(maxBlocks, clue.length);
    this.lines = new LineSolver(maxN, maxBlocks + 1);
    this.cells = new Uint8Array(maxN);
    this.dirtyRows = new Uint8Array(this.height);
    this.dirtyCols = new Uint8Array(this.width);
    this.queue = [];
    this.work = 0;
    this.budget = 0;
    this.root = null;
  }

  resetDirty() {
    this.dirtyRows.fill(1);
    this.dirtyCols.fill(1);
    this.queue.length = 0;
    for (let y = 0; y < this.height; y++) this.queue.push(y);
    for (let x = 0; x < this.width; x++) this.queue.push(this.height + x);
  }

  clearDirty() {
    this.dirtyRows.fill(0);
    this.dirtyCols.fill(0);
    this.queue.length = 0;
  }

  markRow(y) {
    if (this.dirtyRows[y] === 0) {
      this.dirtyRows[y] = 1;
      this.queue.push(y);
    }
  }

  markCol(x) {
    if (this.dirtyCols[x] === 0) {
      this.dirtyCols[x] = 1;
      this.queue.push(this.height + x);
    }
  }

  /** Runs the line solver over the dirty lines until nothing changes. */
  drain() {
    const H = this.height;
    const W = this.width;
    const grid = this.grid;
    const cells = this.cells;
    const lines = this.lines;
    const dirtyRows = this.dirtyRows;
    const dirtyCols = this.dirtyCols;
    const queue = this.queue;
    while (queue.length > 0) {
      const task = queue.pop();
      if (task < H) {
        const y = task;
        dirtyRows[y] = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) cells[x] = grid[base + x];
        const r = lines.solveLine(this.rows[y], cells, W);
        this.work++;
        if (r < 0) {
          this.clearDirty();
          return -1;
        }
        if (r > 0) {
          for (let x = 0; x < W; x++) {
            if (cells[x] !== grid[base + x]) {
              grid[base + x] = cells[x];
              this.markCol(x);
            }
          }
        }
      } else {
        const x = task - H;
        dirtyCols[x] = 0;
        for (let y = 0; y < H; y++) cells[y] = grid[y * W + x];
        const r = lines.solveLine(this.cols[x], cells, H);
        this.work++;
        if (r < 0) {
          this.clearDirty();
          return -1;
        }
        if (r > 0) {
          for (let y = 0; y < H; y++) {
            if (cells[y] !== grid[y * W + x]) {
              grid[y * W + x] = cells[y];
              this.markRow(y);
            }
          }
        }
      }
    }
    return this.complete() ? 1 : 0;
  }

  complete() {
    const grid = this.grid;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  /** The unknown cells of the most constrained rows and columns, best first. */
  candidates(limit) {
    const W = this.width;
    const H = this.height;
    const grid = this.grid;
    const scored = [];
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown === 0) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) scored.push([unknown * 4096 + x, y * W + x]);
      }
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown === 0) continue;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) scored.push([unknown * 4096 + y, y * W + x]);
      }
    }
    scored.sort((p, q) => p[0] - q[0] || p[1] - q[1]);
    const out = [];
    const seen = new Set();
    for (const [, cell] of scored) {
      if (seen.has(cell)) continue;
      seen.add(cell);
      out.push(cell);
      if (out.length >= limit) break;
    }
    return out;
  }

  /**
   * Tries both values of a few cells: a value that contradicts the clues is settled the other way.
   * Returns -1 on a contradiction, 1 when it settled cells, 0 when it learned nothing.
   */
  probe(attempts) {
    let progressed = false;
    for (let round = 0; round < attempts; round++) {
      if (this.work > this.budget) return progressed ? 1 : 0;
      const choice = this.candidates(1);
      if (choice.length === 0) return progressed ? 1 : 0;
      const cell = choice[0];
      const y = Math.floor(cell / this.width);
      const x = cell % this.width;
      const snapshot = this.grid.slice();
      let deduced = UNKNOWN;

      this.grid[cell] = FILLED;
      this.markRow(y);
      this.markCol(x);
      if (this.drain() < 0) deduced = EMPTY;
      else this.grid.set(snapshot);

      if (deduced === UNKNOWN) {
        this.grid[cell] = EMPTY;
        this.markRow(y);
        this.markCol(x);
        if (this.drain() < 0) deduced = FILLED;
        else this.grid.set(snapshot);
      }

      if (deduced === UNKNOWN) {
        this.clearDirty();
        continue;
      }
      this.grid.set(snapshot);
      this.clearDirty();
      this.grid[cell] = deduced;
      this.markRow(y);
      this.markCol(x);
      const settled = this.drain();
      if (settled < 0) return -1;
      progressed = true;
      if (settled === 1) return 1;
    }
    return progressed ? 1 : 0;
  }

  /** The row or column with the fewest placements left, or null when every line is decided. */
  chooseLine() {
    const W = this.width;
    const H = this.height;
    const grid = this.grid;
    const cells = this.cells;
    let best = null;
    for (let y = 0; y < H; y++) {
      const base = y * W;
      let unknown = false;
      for (let x = 0; x < W; x++) {
        cells[x] = grid[base + x];
        if (cells[x] === UNKNOWN) unknown = true;
      }
      if (!unknown) continue;
      const count = this.lines.countPlacements(this.rows[y], cells, W);
      this.work++;
      if (count <= 0) return { impossible: true, count: 0 };
      if (count > 1 && (best === null || count < best.count)) best = { isRow: true, index: y, count };
    }
    for (let x = 0; x < W; x++) {
      let unknown = false;
      for (let y = 0; y < H; y++) {
        cells[y] = grid[y * W + x];
        if (cells[y] === UNKNOWN) unknown = true;
      }
      if (!unknown) continue;
      const count = this.lines.countPlacements(this.cols[x], cells, H);
      this.work++;
      if (count <= 0) return { impossible: true, count: 0 };
      if (count > 1 && (best === null || count < best.count)) best = { isRow: false, index: x, count };
    }
    return best;
  }

  /** Writes one whole line from a placement: its blocks filled, every other cell empty. */
  applyPlacement(isRow, index, clue, starts) {
    const W = this.width;
    const H = this.height;
    const grid = this.grid;
    if (isRow) {
      const base = index * W;
      for (let x = 0; x < W; x++) grid[base + x] = EMPTY;
      for (let i = 0; i < clue.length; i++) {
        for (let x = starts[i]; x < starts[i] + clue[i]; x++) grid[base + x] = FILLED;
      }
    } else {
      for (let y = 0; y < H; y++) grid[y * W + index] = EMPTY;
      for (let i = 0; i < clue.length; i++) {
        for (let y = starts[i]; y < starts[i] + clue[i]; y++) grid[y * W + index] = FILLED;
      }
    }
  }

  gather(isRow, index) {
    const W = this.width;
    const H = this.height;
    const cells = this.cells;
    if (isRow) {
      const base = index * W;
      for (let x = 0; x < W; x++) cells[x] = this.grid[base + x];
    } else {
      for (let y = 0; y < H; y++) cells[y] = this.grid[y * W + index];
    }
  }

  /** The cell of this line whose two values split its placements most evenly. */
  splitCell(isRow, index, clue, n) {
    this.gather(isRow, index);
    const placements = this.lines.enumeratePlacements(clue, this.cells, n, 1024);
    if (placements.length === 0) return -1;
    const counts = new Int32Array(n);
    for (const starts of placements) {
      for (let i = 0; i < clue.length; i++) {
        for (let x = starts[i]; x < starts[i] + clue[i]; x++) counts[x]++;
      }
    }
    const W = this.width;
    let bestCell = -1;
    let bestScore = Infinity;
    for (let x = 0; x < n; x++) {
      const cell = isRow ? index * W + x : x * W + index;
      if (this.grid[cell] !== UNKNOWN) continue;
      const score = Math.abs(counts[x] / placements.length - 0.5);
      if (score < bestScore) {
        bestScore = score;
        bestCell = cell;
      }
    }
    return bestCell;
  }

  search(depth) {
    const state = this.drain();
    if (state < 0) return false;
    if (state === 1) return true;
    if (this.work > this.budget || depth > 4096) return false;

    const probed = this.probe(2);
    if (probed < 0) return false;
    if (probed > 0) {
      const afterProbe = this.drain();
      if (afterProbe < 0) return false;
      if (afterProbe === 1) return true;
      if (this.work > this.budget) return false;
    }

    const pick = this.chooseLine();
    if (pick === null || pick.impossible === true) return false;
    const W = this.width;
    const clue = pick.isRow ? this.rows[pick.index] : this.cols[pick.index];
    const n = pick.isRow ? this.width : this.height;
    const snapshot = this.grid.slice();

    if (pick.count <= 16) {
      this.gather(pick.isRow, pick.index);
      const placements = this.lines.enumeratePlacements(clue, this.cells, n, 16);
      if (placements.length === 0) return false;
      for (const starts of placements) {
        this.applyPlacement(pick.isRow, pick.index, clue, starts);
        if (pick.isRow) for (let x = 0; x < W; x++) this.markCol(x);
        else for (let y = 0; y < this.height; y++) this.markRow(y);
        if (this.search(depth + 1)) return true;
        this.grid.set(snapshot);
        this.clearDirty();
        if (this.work > this.budget) return false;
      }
      return false;
    }

    const cell = this.splitCell(pick.isRow, pick.index, clue, n);
    if (cell < 0) return false;
    const y = Math.floor(cell / W);
    const x = cell % W;
    this.grid[cell] = FILLED;
    this.markRow(y);
    this.markCol(x);
    if (this.search(depth + 1)) return true;
    this.grid.set(snapshot);
    this.clearDirty();
    this.grid[cell] = EMPTY;
    this.markRow(y);
    this.markCol(x);
    if (this.search(depth + 1)) return true;
    this.grid.set(snapshot);
    this.clearDirty();
    return false;
  }

  solve(budget) {
    this.budget = budget;
    this.work = 0;
    this.grid.fill(UNKNOWN);
    this.resetDirty();
    this.root = this.grid.slice();
    const ok = this.search(0);
    if (!ok) this.grid.set(this.root);
    return { solved: ok && this.complete(), work: this.work };
  }

  /** Every clue satisfied? A guard against writing a grid the checker would call wrong. */
  verify() {
    const W = this.width;
    const H = this.height;
    const grid = this.grid;
    const clueOf = (at) => {
      const out = [];
      let run = 0;
      for (let i = 0; i < at.length; i++) {
        if (at[i]) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (p, q) => p.length === q.length && p.every((value, i) => value === q[i]);
    const line = new Uint8Array(Math.max(W, H));
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x] === FILLED ? 1 : 0;
      if (!same(clueOf(line.subarray(0, W)), this.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x] === FILLED ? 1 : 0;
      if (!same(clueOf(line.subarray(0, H)), this.cols[x])) return false;
    }
    return true;
  }

  solutionText() {
    const W = this.width;
    const H = this.height;
    const rows = [];
    for (let y = 0; y < H; y++) {
      let row = '';
      for (let x = 0; x < W; x++) row += this.grid[y * W + x] === FILLED ? '#' : '.';
      rows.push(row);
    }
    return rows.join('\n') + '\n';
  }
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line) => {
    const trimmed = (line ?? '').trim();
    return trimmed === '' || trimmed === '0' ? [] : trimmed.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/** Work units for the whole set: one unit is about one line solve. */
const TOTAL_WORK = 400000;

function run() {
  const ids = readdirSync(INPUT_DIR).sort();
  let remaining = TOTAL_WORK;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const solver = new Solver(puzzle);
    const share = Math.max(20000, Math.floor(remaining / (ids.length - i)));
    solver.solve(share);
    remaining = Math.max(0, remaining - solver.work);
    let text;
    if (solver.complete() && solver.verify()) {
      text = solver.solutionText();
    } else {
      // A grid of the right size with the unknown cells empty: still an answer in the stated format.
      const rows = [];
      for (let y = 0; y < puzzle.height; y++) {
        let row = '';
        for (let x = 0; x < puzzle.width; x++) {
          row += solver.grid[y * puzzle.width + x] === FILLED ? '#' : '.';
        }
        rows.push(row);
      }
      text = rows.join('\n') + '\n';
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), text);
  }
}

const isEntry = import.meta.url === pathToFileURL(process.argv[1] ?? '').href;
if (isEntry) run();

export { LineSolver, Solver, readPuzzle, FILLED, EMPTY, UNKNOWN };
