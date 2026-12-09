// Browser MCTS tests (mirrors tests/test_mcts.py). Run: node --test tests/js/*.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Chess } from '../../web/vendor/chess.js';
import { MCTS } from '../../web/js/mcts.js';
import { fastLegalMoves, positionKey } from '../../web/js/encoding.js';

// uniform policy, "draw" value: the search must find tactics on its own
const uniform = async (planes, n) => ({ policy: new Float32Array(n * 4672), wdl: Float32Array.from({ length: n * 3 }, (_, i) => (i % 3 === 1 ? 1 : 0)) });

function countsFor(chess) {
  const m = new Map();
  m.set(positionKey(chess, fastLegalMoves(chess)), 1);
  return m;
}

for (const [fen, mate] of [
  ['6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1', 'a1a8'],
  ['r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4', 'h5f7'],
]) {
  test(`mate in one: ${mate}`, async () => {
    const chess = new Chess(fen);
    const counts = countsFor(chess);
    const before = [chess.fen(), chess.history().length, JSON.stringify([...counts])];
    const r = await new MCTS(uniform).search(chess, counts, { simulations: 400 });
    assert.deepEqual([chess.fen(), chess.history().length, JSON.stringify([...counts])], before, 'state restored');
    assert.equal(r.bestMove, mate);
    assert.ok(r.q > 0.8); // uniform priors: move-generation order affects how soon the mate is found
    assert.equal(r.moves.reduce((s, m) => s + m.visits, 0), 400);
  });
}

test('K+Q v K: mates, does not stalemate', async () => {
  const chess = new Chess('k7/8/1KQ5/8/8/8/8/8 w - - 0 1');
  const r = await new MCTS(uniform).search(chess, countsFor(chess), { simulations: 600 });
  chess.move({ from: r.bestMove.slice(0, 2), to: r.bestMove.slice(2, 4) });
  assert.ok(chess.isCheckmate(), `played ${r.bestMove}`);
});

test('defends against Qxf7#', async () => {
  const chess = new Chess('r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3');
  const r = await new MCTS(uniform, { fpuReduction: 0 }).search(chess, countsFor(chess), { simulations: 4000 });
  chess.move({ from: r.bestMove.slice(0, 2), to: r.bestMove.slice(2, 4) });
  if (chess.moves({ verbose: true }).some((m) => m.from === 'h5' && m.to === 'f7')) {
    chess.move({ from: 'h5', to: 'f7' });
    assert.ok(!chess.isCheckmate(), `${r.bestMove} allows mate`);
  }
});

test('terminal root, progress callback, tree reuse', async () => {
  const stale = new Chess('7k/5Q2/6K1/8/8/8/8/8 b - - 0 1');
  const t = await new MCTS(uniform).search(stale, countsFor(stale), { simulations: 10 });
  assert.equal(t.bestMove, null); assert.equal(t.q, 0);

  const chess = new Chess();
  const m = new MCTS(uniform);
  let calls = 0;
  const r1 = await m.search(chess, countsFor(chess), { simulations: 300, line: [], onProgress: () => calls++, progressEvery: 0 });
  assert.ok(calls > 0);
  assert.equal(r1.pv[0], r1.bestMove);
  const reply = r1.pv[1];
  chess.move({ from: r1.bestMove.slice(0, 2), to: r1.bestMove.slice(2, 4) });
  chess.move({ from: reply.slice(0, 2), to: reply.slice(2, 4) });
  const r2 = await m.search(chess, countsFor(chess), { simulations: 50, line: [r1.bestMove, reply] });
  assert.ok(r2.nodes > 50, 'reused subtree should already have visits');
});
