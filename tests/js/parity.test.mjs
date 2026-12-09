// Python <-> JavaScript encoding parity.  Run:  node --test tests/js/
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Chess } from '../../web/vendor/chess.js';
import * as E from '../../web/js/encoding.js';

const golden = JSON.parse(readFileSync(new URL('../golden/encoding_golden.json', import.meta.url)));

test('constants', () => {
  assert.equal(E.POLICY_SIZE, golden.policy_size);
  assert.equal(E.NUM_PLANES, golden.num_planes);
});

test('every golden position: compact encoding, legal moves + indices, terminal value', () => {
  let positions = 0, planesChecked = 0;
  for (const g of golden.games) {
    const chess = new Chess(g.start);
    const counts = new Map();
    const bump = (k) => { counts.set(k, (counts.get(k) || 0) + 1); return counts.get(k); };
    for (let i = 0; i < g.positions.length; i++) {
      const exp = g.positions[i];
      const ctx = `${g.start} after ${g.moves.slice(0, i).join(' ')}`;
      const moves = E.legalMoves(chess);
      const fast = E.fastLegalMoves(chess);
      assert.deepEqual(Object.fromEntries(fast.map((m) => [m.uci, m.index])),
                       Object.fromEntries(moves.map((m) => [m.uci, m.index])), `fast movegen ${ctx}`);
      assert.equal(E.positionKey(chess, fast), E.positionKey(chess, moves), `key ${ctx}`);
      const reps = bump(E.positionKey(chess, moves));
      const c = E.boardToCompact(chess, reps > 1, moves);
      const mb = Array.from(c.mailbox, (x) => '0123456789abc'[x]).join('');
      assert.equal(mb, exp.mailbox, `mailbox ${ctx}`);
      assert.equal(c.flags, exp.flags, `flags ${ctx}`);
      assert.equal(c.ep, exp.ep, `ep ${ctx}`);
      assert.equal(c.halfmove, exp.halfmove, `halfmove ${ctx}`);
      const got = Object.fromEntries(moves.map((m) => [m.uci, m.index]));
      assert.deepEqual(got, exp.moves, `moves ${ctx}`);
      assert.equal(E.terminalValue(chess, moves, reps), exp.terminal, `terminal ${ctx}`);
      assert.deepEqual(E.boardToCompact(chess, reps > 1, fast), c, `compact via fast moves ${ctx}`);
      if (exp.planes_nonzero) {
        const planes = E.compactToPlanes(c);
        const nz = [];
        planes.forEach((v, j) => { if (v !== 0) nz.push(j); });
        assert.deepEqual(nz, exp.planes_nonzero, `planes ${ctx}`);
        assert.equal(planes[18 * 64], Math.fround(exp.halfmove_value), `halfmove plane ${ctx}`);
        planesChecked++;
      }
      positions++;
      if (i < g.moves.length) {
        const u = g.moves[i];
        chess.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
      }
    }
  }
  console.log(`  checked ${positions} positions (${planesChecked} with full planes)`);
  assert.ok(positions > 5000);
});

test('terminal rule cases', () => {
  for (const t of golden.terminal_cases) {
    const chess = new Chess(t.fen);
    const moves = E.legalMoves(chess);
    assert.equal(E.isInsufficientMaterial(chess), t.insufficient, `insufficient ${t.fen}`);
    assert.equal(E.terminalValue(chess, moves, 1), t.terminal, `terminal ${t.fen}`);
  }
});
