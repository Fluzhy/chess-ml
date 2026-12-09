// Board / move encoding — JavaScript twin of engine/encoding.py.
// MUST stay byte-for-byte identical in behaviour: verified by tests/js/parity.test.mjs
// against golden vectors produced by Python (tests/make_golden.py).
//
// Everything is from the side to move's point of view: if Black is to move, squares are
// mirrored vertically (sq ^ 56) and colours swapped. Square index = rank*8 + file (a1 = 0).

export const NUM_PLANES = 20;
export const POLICY_SIZE = 73 * 64; // 4672
export const EP_NONE = 255;
export const F_OUR_OO = 1, F_OUR_OOO = 2, F_THEIR_OO = 4, F_THEIR_OOO = 8, F_REPETITION = 16;
const P_REPETITION = 12, P_CASTLING = 13, P_EP = 17, P_HALFMOVE = 18, P_ONES = 19;

const PIECE_CODE = { p: 1, n: 2, b: 3, r: 4, q: 5, k: 6 };
const QUEEN_DIRS = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
const KNIGHT_DIRS = [[2, 1], [1, 2], [-1, 2], [-2, 1], [-2, -1], [-1, -2], [1, -2], [2, -1]];
const UNDERPROMO = ['n', 'b', 'r'];

export const squareIndex = (name) => (name.charCodeAt(1) - 49) * 8 + (name.charCodeAt(0) - 97);
export const squareName = (sq) => String.fromCharCode(97 + (sq & 7)) + String.fromCharCode(49 + (sq >> 3));

// ---------------------------------------------------------------- moves

/** Policy index of a move given as square names (e.g. 'e2','e4', promotion 'q'|...), for side `turn` ('w'|'b'). */
export function encodeMove(from, to, promotion, turn) {
  return encodeMoveSq(squareIndex(from), squareIndex(to), promotion, turn);
}

/** Same with square indices (a1 = 0). */
export function encodeMoveSq(f, t, promotion, turn) {
  if (turn === 'b') { f ^= 56; t ^= 56; }
  const dr = (t >> 3) - (f >> 3), df = (t & 7) - (f & 7);
  let type;
  if (promotion && promotion !== 'q') {
    type = 64 + UNDERPROMO.indexOf(promotion) * 3 + (df + 1);
  } else {
    type = KNIGHT_DIRS.findIndex(([r, c]) => r === dr && c === df);
    if (type >= 0) type += 56;
    else {
      const dist = Math.max(Math.abs(dr), Math.abs(df));
      const d = QUEEN_DIRS.findIndex(([r, c]) => r * dist === dr && c * dist === df);
      if (d < 0) throw new Error(`unencodable move ${from}${to}`);
      type = d * 7 + (dist - 1);
    }
  }
  return type * 64 + f;
}

/** Legal moves of a chess.js instance: [{from, to, promotion, san, uci, index}] */
export function legalMoves(chess) {
  const turn = chess.turn();
  return chess.moves({ verbose: true }).map((m) => ({
    from: m.from, to: m.to, promotion: m.promotion, san: m.san, flags: m.flags,
    uci: m.from + m.to + (m.promotion || ''),
    index: encodeMove(m.from, m.to, m.promotion, turn),
  }));
}

/**
 * Fast legal move generation for the engine. Uses chess.js's internal move generator
 * (the public verbose API also computes SAN and FENs for every move, ~50x slower).
 * The vendored chess.js version is pinned, and this path is covered by the parity test.
 * Returns [{internal, from, to, promotion, ep, uci, index}]; play with chess._makeMove(m.internal).
 */
const BIT_EP_CAPTURE = 8;
const sq88ToIndex = (s) => (7 - (s >> 4)) * 8 + (s & 7);
export function fastLegalMoves(chess) {
  const turn = chess.turn();
  return chess._moves({ legal: true }).map((m) => {
    const f = sq88ToIndex(m.from), t = sq88ToIndex(m.to);
    const from = squareName(f), to = squareName(t);
    return {
      internal: m, from, to, promotion: m.promotion, ep: (m.flags & BIT_EP_CAPTURE) !== 0,
      uci: from + to + (m.promotion || ''), index: encodeMoveSq(f, t, m.promotion, turn),
    };
  });
}

// ---------------------------------------------------------------- positions

/** En-passant target square name if an en-passant capture is *legal*, else null.
 *  Accepts moves from legalMoves() (flags string) or fastLegalMoves() (ep boolean). */
export function legalEpSquare(moves) {
  for (const m of moves) if (m.ep === true || (m.flags && m.flags.includes('e'))) return m.to;
  return null;
}

/** Repetition key: placement, side to move, castling rights, legal ep square. */
export function positionKey(chess, moves = null) {
  const f = chess.fen().split(' ');
  const ep = legalEpSquare(moves || chess.moves({ verbose: true }));
  return `${f[0]} ${f[1]} ${f[2]} ${ep || '-'}`;
}

/**
 * Compact encoding: {mailbox: Uint8Array(64), flags, ep, halfmove}
 * `repetition`: whether the current position occurred earlier in the game.
 */
export function boardToCompact(chess, repetition, moves = null) {
  const us = chess.turn(), flip = us === 'b';
  const mailbox = new Uint8Array(64);
  const rows = chess.board(); // rows[0] is rank 8
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const p = rows[r][c];
      if (!p) continue;
      let sq = (7 - r) * 8 + c;
      if (flip) sq ^= 56;
      mailbox[sq] = PIECE_CODE[p.type] + (p.color === us ? 0 : 6);
    }
  }
  const them = us === 'w' ? 'b' : 'w';
  const cu = chess.getCastlingRights(us), ct = chess.getCastlingRights(them);
  let flags = 0;
  if (cu.k) flags |= F_OUR_OO;
  if (cu.q) flags |= F_OUR_OOO;
  if (ct.k) flags |= F_THEIR_OO;
  if (ct.q) flags |= F_THEIR_OOO;
  if (repetition) flags |= F_REPETITION;
  const epName = legalEpSquare(moves || chess.moves({ verbose: true }));
  let ep = EP_NONE;
  if (epName) ep = flip ? squareIndex(epName) ^ 56 : squareIndex(epName);
  const halfmove = Math.min(parseInt(chess.fen().split(' ')[4], 10), 255);
  return { mailbox, flags, ep, halfmove };
}

/** Write the (20, 8, 8) float32 planes of a compact position into `out` at `offset`. */
export function compactToPlanes(c, out = new Float32Array(NUM_PLANES * 64), offset = 0) {
  out.fill(0, offset, offset + NUM_PLANES * 64);
  for (let sq = 0; sq < 64; sq++) {
    const code = c.mailbox[sq];
    if (code) out[offset + (code - 1) * 64 + sq] = 1;
  }
  const fill = (plane, v) => out.fill(v, offset + plane * 64, offset + (plane + 1) * 64);
  if (c.flags & F_REPETITION) fill(P_REPETITION, 1);
  [F_OUR_OO, F_OUR_OOO, F_THEIR_OO, F_THEIR_OOO].forEach((bit, i) => { if (c.flags & bit) fill(P_CASTLING + i, 1); });
  if (c.ep !== EP_NONE) out[offset + P_EP * 64 + c.ep] = 1;
  fill(P_HALFMOVE, Math.fround(Math.min(c.halfmove / 100, 1)));
  fill(P_ONES, 1);
  return out;
}

// ---------------------------------------------------------------- game rules

function insufficientFor(pieces, color) {
  // Port of python-chess Board.has_insufficient_material(color)
  const mine = pieces.filter((p) => p.color === color);
  const theirs = pieces.filter((p) => p.color !== color);
  if (mine.some((p) => p.type === 'p' || p.type === 'r' || p.type === 'q')) return false;
  if (mine.some((p) => p.type === 'n')) {
    return mine.length <= 2 && !theirs.some((p) => p.type !== 'k' && p.type !== 'q');
  }
  if (mine.some((p) => p.type === 'b')) {
    const bishops = pieces.filter((p) => p.type === 'b');
    const dark = bishops.filter((p) => p.dark).length;
    const sameColour = dark === 0 || dark === bishops.length;
    return sameColour && !pieces.some((p) => p.type === 'p' || p.type === 'n');
  }
  return true;
}

export function isInsufficientMaterial(chess) {
  const pieces = [];
  const rows = chess.board();
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const p = rows[r][c];
    if (p) pieces.push({ type: p.type, color: p.color, dark: ((7 - r) + c) % 2 === 0 });
  }
  return insufficientFor(pieces, 'w') && insufficientFor(pieces, 'b');
}

/**
 * Exact game value for the side to move if the game is over, else null.
 * Same rules and precedence as engine/evaluator.py terminal_value:
 * no legal moves (mate -1 / stalemate 0) > insufficient material > 50-move rule > threefold.
 * `repetitions`: how many times the current position has occurred (including now).
 */
export function terminalValue(chess, moves, repetitions) {
  if (moves.length === 0) return chess.inCheck() ? -1 : 0;
  if (isInsufficientMaterial(chess)) return 0;
  if (parseInt(chess.fen().split(' ')[4], 10) >= 100) return 0;
  if (repetitions >= 3) return 0;
  return null;
}

export function terminalReason(chess, moves, repetitions) {
  if (moves.length === 0) return chess.inCheck() ? 'checkmate' : 'stalemate';
  if (isInsufficientMaterial(chess)) return 'insufficient material';
  if (parseInt(chess.fen().split(' ')[4], 10) >= 100) return '50-move rule';
  if (repetitions >= 3) return 'threefold repetition';
  return null;
}
