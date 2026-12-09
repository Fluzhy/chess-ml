// Engine Web Worker: loads the ONNX network with onnxruntime-web (WASM) and runs MCTS,
// so the page never freezes. Messages:
//   in : {type:'init', modelUrl}
//        {type:'search', id, startFen, moves:[uci], simulations, mode:'play'|'analyze', randomize}
//        {type:'stop'}
//   out: {type:'ready', info} | {type:'error', message}
//        {type:'progress', id, info} | {type:'result', id, info}
import * as ort from '../vendor/ort.wasm.min.mjs';
import { Chess } from '../vendor/chess.js';
import { MCTS } from './mcts.js';
import { fastLegalMoves, positionKey } from './encoding.js';

let session = null;
let mcts = null;
let latestId = 0;   // newest search requested: any older search is obsolete
let stoppedId = 0;  // searches with id <= stoppedId must stop
let busy = Promise.resolve();
const obsolete = (id) => id !== latestId || id <= stoppedId;

async function evaluate(planes, n) {
  const out = await session.run({ planes: new ort.Tensor('float32', planes, [n, 20, 8, 8]) });
  return { policy: out.policy.data, wdl: out.wdl.data };
}

async function init(modelUrl) {
  ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
  // Multi-threading needs cross-origin isolation (not available on GitHub Pages); 1 thread is fine.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const t0 = performance.now();
  session = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  mcts = new MCTS(evaluate, { batchSize: 8 });
  // warm-up + speed estimate
  const t1 = performance.now();
  const r = await evaluate(new Float32Array(8 * 1280), 8);
  const ms = performance.now() - t1;
  let meta = null;
  try { meta = await (await fetch(modelUrl.replace(/\.onnx$/, '.json'))).json(); } catch { /* optional */ }
  return { loadMs: Math.round(t1 - t0), batch8Ms: Math.round(ms), threads: ort.env.wasm.numThreads, meta, ok: r.policy.length === 8 * 4672 };
}

function buildPosition(startFen, moves) {
  const chess = new Chess(startFen);
  const counts = new Map();
  const bump = () => { const k = positionKey(chess, fastLegalMoves(chess)); counts.set(k, (counts.get(k) || 0) + 1); };
  bump();
  for (const u of moves) {
    chess.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
    bump();
  }
  return { chess, counts };
}

function pickMove(info, randomize, ply) {
  // Opening variety in play mode: early on, pick among clearly good moves at random,
  // weighted by visits^2 (so the engine doesn't play the same game every time).
  if (!randomize || ply >= 10 || !info.moves.length) return info.bestMove;
  const top = info.moves[0].visits;
  const cands = info.moves.filter((m) => m.visits >= 0.25 * top && m.visits > 0);
  const w = cands.map((m) => m.visits * m.visits);
  let r = Math.random() * w.reduce((a, b) => a + b, 0);
  for (let i = 0; i < cands.length; i++) { r -= w[i]; if (r <= 0) return cands[i].uci; }
  return info.bestMove;
}

async function search(msg) {
  if (obsolete(msg.id)) return; // superseded while queued
  const { chess, counts } = buildPosition(msg.startFen, msg.moves);
  const line = [msg.startFen, ...msg.moves];
  const info = await mcts.search(chess, counts, {
    simulations: msg.simulations,
    line,
    progressEvery: msg.mode === 'analyze' ? 200 : 400,
    shouldStop: () => obsolete(msg.id),
    onProgress: (p) => self.postMessage({ type: 'progress', id: msg.id, info: p }),
  });
  if (!info.terminal) info.move = pickMove(info, msg.randomize, msg.moves.length);
  self.postMessage({ type: 'result', id: msg.id, info });
}

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'stop') { stoppedId = latestId; return; }
  if (msg.type === 'search') latestId = msg.id;
  // serialize work: a new search starts only after the previous one finished
  busy = busy.then(async () => {
    try {
      if (msg.type === 'init') self.postMessage({ type: 'ready', info: await init(msg.modelUrl) });
      else if (msg.type === 'search') await search(msg);
    } catch (err) {
      self.postMessage({ type: 'error', id: msg.id, message: String(err && err.message || err) });
    }
  });
};
