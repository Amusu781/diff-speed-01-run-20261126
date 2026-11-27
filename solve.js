// solve.js — a faster drop-in for makefun-diff 1.0.0.
//
// The contract: run({ old, new }) returns, as one JSON string... no — as one
// plain string, exactly the patch makefun-diff 1.0.0 returns for the two texts.
// (The harness wraps each answer in JSON itself; run returns the patch string.)
//
// Semantics reproduced exactly (see the kit's RULES.txt):
// - A text is cut after every "\n" only; a last line with no "\n" is a line too.
//   Two lines are equal only when they are the same code units, newline or its
//   absence included.
// - Edit script: keep the common prefix, then the common suffix of what is
//   left; between them Myers's greedy search from the first lines, keeping on
//   each diagonal the path furthest into the old text, taking the deletion's
//   path on a deletion/insertion tie, never moving past either text's end,
//   pruning no edge diagonal, following every run of equal lines as far as it
//   goes; the first path to reach both ends is the script.
// - Patch: header "makefun-diff/1 old=N new=M hunks=H deleted=D inserted=I",
//   then per hunk "@ os ol ns nl" and one line per covered line ("=" kept,
//   "-" deleted, "+" inserted). Each change run lists deletions before
//   insertions and shows up to 3 kept lines before and after; two runs at
//   most 6 kept lines apart share a hunk. A line ending its text with no
//   newline is written with one and followed by a "%" line. Identical texts
//   give the header line alone.
//
// Speed shape (what makes this faster than the house baseline, which builds a
// linked list of path objects per diagonal step):
// - Lines are interned once to small integer ids (one shared Map), so every
//   line comparison in the search is a single integer compare. The
//   newline-or-its-absence is folded into the id (bitwise-not of the base id
//   for a last line with no newline), so equality stays one compare.
// - The Myers search runs on Int32Arrays: each depth's furthest-x row is
//   written straight into one flat triangular history (which the backtrack
//   then reads to rebuild the exact same script the greedy search chose),
//   and the diagonal k-1 value is carried in a local from the previous step,
//   so the hot loop does one history load and one history store per diagonal.
// - The patch is built in one pass, pushing the op, the raw line and its
//   newline as separate pieces so no per-line string is ever built.

const CONTEXT = 3;

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;

/** Base (row) offset of depth d in the flat triangular history: d rows before it hold 1+2+...+d entries. */
function rowBase(d) {
  return (d * (d + 1)) >> 1;
}

/**
 * The edit runs of the middle slices A[0..n) into B[0..m) (interned line ids),
 * as [{ kind, count }] in order, exactly as makefun-diff's greedy search
 * chooses them. `hist` is a growable { arr: Int32Array } holding the history.
 */
function myersRuns(A, B, n, m, hist) {
  function ensure(need) {
    if (need > hist.arr.length) {
      let cap = hist.arr.length || 1024;
      while (cap < need) cap *= 2;
      const next = new Int32Array(cap);
      next.set(hist.arr);
      hist.arr = next;
    }
  }

  // Depth 0: the snake from (0, 0) along diagonal 0.
  let x = 0;
  while (x < n && x < m && A[x] === B[x]) x++;
  ensure(1);
  hist.arr[0] = x;
  if (x === n && x === m) return [];

  const maxD = n + m;
  // The forward pass writes each depth's row straight into the flat history
  // (row d at base d*(d+1)/2, d+1 entries, index j = (k+d)/2), reading the
  // previous row from the same array: no second row copy, and the
  // diagonal k-1 value is carried in a local from the previous step.
  let D = -1;
  let K = 0;

  outer: for (let d = 1; d <= maxD; d++) {
    const base = rowBase(d);
    const basePrev = rowBase(d - 1);
    ensure(base + d + 1);
    const H = hist.arr;
    let x1 = -1; // V[d-1][k-1], carried from the previous j
    let k = -d;
    let ip = basePrev; // index of V[d-1][k+1] in the previous row
    let ib = base; // index of V[d][k] in this row
    for (let j = 0; j <= d; j++, k += 2) {
      const x2 = j < d ? H[ip] : -1;
      ip++;
      let byDel = -2;
      let byIns = -2;
      if (x1 >= 0 && x1 < n) byDel = x1 + 1;
      if (x2 >= 0 && x2 - k - 1 < m) byIns = x2;
      if (byDel === -2 && byIns === -2) {
        H[ib++] = -1;
        x1 = x2;
        continue;
      }
      // Furthest into the old text wins; the deletion wins a tie.
      let xx = byDel >= byIns ? byDel : byIns;
      let y = xx - k;
      while (xx < n && y < m && A[xx] === B[y]) {
        xx++;
        y++;
      }
      H[ib++] = xx;
      if (xx === n && y === m) {
        D = d;
        K = k;
        break outer;
      }
      x1 = x2;
    }
  }
  if (D < 0) throw new Error('makefun-diff: the search ended without reaching both ends');

  // Backtrack the exact script the forward pass chose, collecting
  // [edit, following keep-run] pairs in reverse, then the depth-0 snake.
  const rev = [];
  let d = D;
  let k = K;
  let xEnd = hist.arr[rowBase(D) + ((K + D) >> 1)];
  while (d > 0) {
    const basePrev = rowBase(d - 1);
    const j = (k + d) >> 1;
    const x1 = j > 0 ? hist.arr[basePrev + j - 1] : -1;
    const x2 = j < d ? hist.arr[basePrev + j] : -1;
    const validDel = x1 >= 0 && x1 < n;
    const validIns = x2 >= 0 && x2 - (k + 1) < m;
    const byDel = validDel ? x1 + 1 : -2;
    const byIns = validIns ? x2 : -2;
    let op;
    let xBefore;
    let prevK;
    if (byDel >= byIns) {
      op = DELETE;
      xBefore = byDel;
      prevK = k - 1;
    } else {
      op = INSERT;
      xBefore = byIns;
      prevK = k + 1;
    }
    const snake = xEnd - xBefore;
    // In the reversed list the keep goes before its edit, so that reversing
    // the whole list puts the edit first and its following keep after it.
    if (snake > 0) rev.push([KEEP, snake]);
    rev.push([op, 1]);
    k = prevK;
    d--;
    xEnd = hist.arr[rowBase(d) + ((k + d) >> 1)];
  }
  const first = hist.arr[0];
  if (first > 0) rev.push([KEEP, first]);

  const runs = [];
  for (let i = rev.length - 1; i >= 0; i--) {
    const kind = rev[i][0];
    const count = rev[i][1];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === kind) last[1] += count;
    else runs.push([kind, count]);
  }
  return runs;
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const oldText = input.old;
  const newText = input.new;
  // Fast path: identical texts are the header line alone.
  if (oldText === newText) {
    const parts0 = oldText.split('\n');
    const n0 = parts0.length - 1 + (parts0[parts0.length - 1] !== '' ? 1 : 0);
    return `makefun-diff/1 old=${n0} new=${n0} hunks=0 deleted=0 inserted=0\n`;
  }

  // Split into lines (parts have no "\n"; a line's "\n" is implied by its index).
  const aParts = oldText.split('\n');
  const bParts = newText.split('\n');
  const aLast = aParts.length - 1;
  const bLast = bParts.length - 1;
  const n = aLast + (aParts[aLast] !== '' ? 1 : 0);
  const m = bLast + (bParts[bLast] !== '' ? 1 : 0);

  // Intern every line to an integer id, shared across both texts. A last line
  // with no newline gets the bitwise-not of its base id, so it never equals
  // the same text with a newline (and equals another bare copy of itself).
  const map = new Map();
  const A = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let id = map.get(aParts[i]);
    if (id === undefined) {
      id = map.size;
      map.set(aParts[i], id);
    }
    A[i] = i === n - 1 && aParts.length === n ? ~id : id;
  }
  const B = new Int32Array(m);
  for (let j = 0; j < m; j++) {
    let id = map.get(bParts[j]);
    if (id === undefined) {
      id = map.size;
      map.set(bParts[j], id);
    }
    B[j] = j === m - 1 && bParts.length === m ? ~id : id;
  }

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const n2 = n - prefix - suffix;
  const m2 = m - prefix - suffix;
  const middle =
    n2 === 0 && m2 === 0
      ? []
      : myersRuns(A.subarray(prefix, prefix + n2), B.subarray(prefix, prefix + m2), n2, m2, { arr: new Int32Array(1 << 20) });

  // Full runs: prefix keep, middle runs, suffix keep, merging adjacent keeps.
  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === kind) last[1] += count;
    else runs.push([kind, count]);
  };
  pushRun(KEEP, prefix);
  for (let i = 0; i < middle.length; i++) pushRun(middle[i][0], middle[i][1]);
  pushRun(KEEP, suffix);

  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let r = 0; r < runs.length; r++) {
    const kind = runs[r][0];
    const count = runs[r][1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DELETE) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one.
  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 2 * CONTEXT) h.push(c);
    else hunks.push([c]);
  }

  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  // A line as the patch writes it: op, the line, a newline, and "%" on a line
  // of its own when the line had none. parts[i] has no "\n"; line i ends with
  // one exactly when i < parts.length - 1, so the last part (when it is a
  // real line) is the only one without.
  const writeLine = (op, parts, idx) => {
    out.push(op, parts[idx], '\n');
    if (idx === parts.length - 1) out.push('%\n');
  };
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - CONTEXT);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(CONTEXT, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) writeLine('=', aParts, at);
      for (let i = 0; i < c.dels; i++) writeLine('-', aParts, c.o + i);
      for (let i = 0; i < c.ins; i++) writeLine('+', bParts, c.p + i);
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) writeLine('=', aParts, at);
  }
  return out.join('');
}
