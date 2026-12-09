// PUCT Monte Carlo Tree Search — JavaScript port of engine/mcts.py.
// Works on a chess.js instance using its fast internal move API (see encoding.js).
import {
  fastLegalMoves, positionKey, boardToCompact, compactToPlanes, terminalValue,
  NUM_PLANES, POLICY_SIZE,
} from './encoding.js';

export const DEFAULTS = {
  simulations: 200, batchSize: 8, cInit: 1.25, cBase: 19652, fpuReduction: 0.25, virtualLoss: 1,
};
const PLANE_SIZE = NUM_PLANES * 64;

class Node {
  constructor() {
    this.moves = null; this.P = null; this.N = null; this.W = null; this.children = null;
    this.value = 0; this.terminal = null; this.wdl = null; this.pending = false;
  }
  get expanded() { return this.moves !== null; }
  expand(moves, priors, value, wdl) {
    const n = moves.length;
    this.moves = moves; this.P = Float64Array.from(priors);
    this.N = new Float64Array(n); this.W = new Float64Array(n);
    this.children = new Array(n).fill(null);
    this.value = value; this.wdl = wdl; this.pending = false;
  }
  visits() { let s = 0; for (let i = 0; i < this.N.length; i++) s += this.N[i]; return s; }
}

function softmaxAt(logits, offset, moves) {
  let mx = -Infinity;
  for (const m of moves) mx = Math.max(mx, logits[offset + m.index]);
  const out = new Float64Array(moves.length);
  let sum = 0;
  moves.forEach((m, i) => { out[i] = Math.exp(logits[offset + m.index] - mx); sum += out[i]; });
  for (let i = 0; i < out.length; i++) out[i] /= sum;
  return out;
}

/**
 * evaluate(planes: Float32Array(n*1280), n) -> Promise<{policy: Float32Array(n*4672), wdl: Float32Array(n*3)}>
 * counts: Map positionKey -> occurrences in the game so far (including the current position).
 */
export class MCTS {
  constructor(evaluate, cfg = {}) {
    this.evaluate = evaluate;
    this.cfg = { ...DEFAULTS, ...cfg };
    this.root = null; this.rootLine = null;
  }

  _c(n) { return this.cfg.cInit + Math.log((n + this.cfg.cBase + 1) / this.cfg.cBase); }

  _select(node) {
    const n = node.visits();
    const fpu = node.value - this.cfg.fpuReduction;
    const cs = this._c(n) * Math.sqrt(Math.max(n, 1));
    let best = 0, bestScore = -Infinity;
    for (let i = 0; i < node.P.length; i++) {
      const q = node.N[i] > 0 ? node.W[i] / node.N[i] : fpu;
      const s = q + cs * node.P[i] / (1 + node.N[i]);
      if (s > bestScore) { bestScore = s; best = i; }
    }
    return best;
  }

  async _evalLeaves(leaves) {
    const n = leaves.length;
    const planes = new Float32Array(n * PLANE_SIZE);
    leaves.forEach((l, i) => compactToPlanes(l.compact, planes, i * PLANE_SIZE));
    const { policy, wdl } = await this.evaluate(planes, n);
    return leaves.map((l, i) => {
      const w = [wdl[i * 3], wdl[i * 3 + 1], wdl[i * 3 + 2]];
      return { priors: softmaxAt(policy, i * POLICY_SIZE, l.moves), value: w[0] - w[2], wdl: w };
    });
  }

  static _backup(path, value, vl) {
    for (let k = path.length - 1; k >= 0; k--) {
      const [node, i] = path[k];
      value = -value;
      node.W[i] += value + vl;
    }
  }

  /** Reuse the previous tree if `line` (list of UCI moves from the game start) extends it. */
  _reuse(line) {
    if (!this.root || !this.rootLine || line.length < this.rootLine.length) return null;
    for (let i = 0; i < this.rootLine.length; i++) if (this.rootLine[i] !== line[i]) return null;
    let node = this.root;
    for (const uci of line.slice(this.rootLine.length)) {
      if (!node || !node.expanded) return null;
      const i = node.moves.findIndex((m) => m.uci === uci);
      node = i >= 0 ? node.children[i] : null;
    }
    return node && node.expanded ? node : null;
  }

  /**
   * Search the current position of `chess`.
   * opts: {simulations, line (UCI moves from start, for tree reuse), onProgress(info), shouldStop(), progressEvery}
   */
  async search(chess, counts, opts = {}) {
    const sims = opts.simulations ?? this.cfg.simulations;
    const vl = this.cfg.virtualLoss;
    const rootMoves = fastLegalMoves(chess);
    const rootKey = positionKey(chess, rootMoves);
    const t = terminalValue(chess, rootMoves, counts.get(rootKey) || 1);
    if (t !== null) return { bestMove: null, q: t, terminal: true, moves: [], pv: [], nodes: 0 };

    let root = opts.line ? this._reuse(opts.line) : null;
    if (!root) {
      root = new Node();
      const compact = boardToCompact(chess, (counts.get(rootKey) || 1) > 1, rootMoves);
      const [r] = await this._evalLeaves([{ compact, moves: rootMoves }]);
      root.expand(rootMoves, r.priors, r.value, r.wdl);
    }
    this.root = root; this.rootLine = opts.line ? [...opts.line] : null;

    const startVisits = root.visits();
    let done = 0, lastProgress = 0;
    const t0 = performance.now();
    while (done < sims) {
      if (opts.shouldStop && opts.shouldStop()) break;
      const pending = [];
      const want = Math.min(this.cfg.batchSize, sims - done);
      for (let b = 0; b < want; b++) {
        let node = root;
        const path = [], undo = [];
        let collided = false;
        for (;;) {
          const i = this._select(node);
          node.N[i] += 1; node.W[i] -= vl;
          path.push([node, i]);
          chess._makeMove(node.moves[i].internal);
          let child = node.children[i];
          if (child === null) {
            child = new Node();
            node.children[i] = child;
            const moves = fastLegalMoves(chess);
            const key = positionKey(chess, moves);
            const reps = (counts.get(key) || 0) + 1;
            counts.set(key, reps); undo.push(key);
            const tv = terminalValue(chess, moves, reps);
            if (tv !== null) {
              child.terminal = tv; child.value = tv;
              MCTS._backup(path, tv, vl); done++;
            } else {
              child.pending = true;
              pending.push({ path, leaf: child, compact: boardToCompact(chess, reps > 1, moves), moves });
            }
            break;
          }
          if (child.terminal !== null) { MCTS._backup(path, child.terminal, vl); done++; break; }
          if (child.pending) { collided = true; break; }
          // track repetitions along the path for deeper nodes
          const key = positionKey(chess, child.moves);
          counts.set(key, (counts.get(key) || 0) + 1); undo.push(key);
          node = child;
        }
        for (let k = path.length - 1; k >= 0; k--) chess._undoMove();
        for (const key of undo) { const c = counts.get(key) - 1; if (c) counts.set(key, c); else counts.delete(key); }
        if (collided) {
          for (const [n, i] of path) { n.N[i] -= 1; n.W[i] += vl; }
          break;
        }
      }
      if (pending.length) {
        const results = await this._evalLeaves(pending);
        pending.forEach((p, k) => {
          const r = results[k];
          p.leaf.expand(p.moves, r.priors, r.value, r.wdl);
          MCTS._backup(p.path, r.value, vl);
          done++;
        });
      }
      const now = performance.now();
      if (opts.onProgress && now - lastProgress > (opts.progressEvery ?? 250)) {
        lastProgress = now;
        opts.onProgress(this._summary(root, done, now - t0));
        await new Promise((r) => setTimeout(r, 0)); // let 'stop' messages in
      }
    }
    const out = this._summary(root, done, performance.now() - t0);
    out.newVisits = root.visits() - startVisits;
    return out;
  }

  _summary(root, sims, ms) {
    const total = root.visits();
    const order = [...root.moves.keys()].sort((a, b) => (root.N[b] - root.N[a]) || (root.P[b] - root.P[a]));
    const pv = [];
    let node = root;
    while (node && node.expanded && node.visits() > 0) {
      let bi = 0;
      for (let i = 1; i < node.N.length; i++) if (node.N[i] > node.N[bi]) bi = i;
      pv.push(node.moves[bi].uci);
      node = node.children[bi];
    }
    let wsum = 0; for (let i = 0; i < root.W.length; i++) wsum += root.W[i];
    return {
      bestMove: root.moves[order[0]].uci,
      q: total ? wsum / total : root.value,
      wdl: root.wdl,
      nodes: total, sims, ms,
      moves: order.map((i) => ({
        uci: root.moves[i].uci, visits: root.N[i], prior: root.P[i],
        q: root.N[i] ? root.W[i] / root.N[i] : null,
      })),
      pv,
    };
  }
}
