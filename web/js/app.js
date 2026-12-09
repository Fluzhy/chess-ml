import { Chess } from '../vendor/chess.js';
import { Board } from './board.js';
import { fastLegalMoves, positionKey, terminalReason } from './encoding.js';

const START = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';
const STRENGTHS = [
  { sims: 1, label: 'Instinct', desc: 'network only, no search' },
  { sims: 16, label: 'Easy', desc: '16 simulations' },
  { sims: 64, label: 'Medium', desc: '64 simulations' },
  { sims: 200, label: 'Strong', desc: '200 simulations' },
  { sims: 800, label: 'Stronger', desc: '800 simulations' },
  { sims: 2000, label: 'Max', desc: '2000 simulations (slow on phones)' },
];
const ANALYSIS_LIMIT = 20000;
const STORE_KEY = 'chessml-state-v1';

const $ = (s) => document.querySelector(s);
const state = {
  startFen: START,
  moves: [],          // [{uci, san}]
  view: null,         // ply being viewed (null = latest)
  mode: 'play',       // 'play' | 'analyze'
  userColor: 'w',
  sims: 200,
  orientation: 'w',
  engineReady: false,
  thinking: false,
  analyzing: false,
  searchId: 0,
  lastInfo: null,
  gameOver: null,
};

// ------------------------------------------------------------------ engine
const worker = new Worker(new URL('./engine-worker.js', import.meta.url), { type: 'module' });
worker.onmessage = (e) => onEngineMessage(e.data);
worker.onerror = (e) => setStatus(`Engine failed to start: ${e.message || 'worker error'}`, true);
worker.postMessage({ type: 'init', modelUrl: new URL('../model/model.onnx', import.meta.url).href });

function engineSearch(mode, sims) {
  const id = ++state.searchId;
  const ply = currentPly();
  worker.postMessage({
    type: 'search', id, mode, simulations: sims, randomize: mode === 'play',
    startFen: state.startFen, moves: state.moves.slice(0, ply).map((m) => m.uci),
  });
  return id;
}
function engineStop() { worker.postMessage({ type: 'stop' }); state.searchId++; }

function onEngineMessage(msg) {
  if (msg.type === 'ready') {
    state.engineReady = true;
    const m = msg.info.meta?.config;
    $('#model-info').textContent = m
      ? `Model: ${m.blocks}×${m.filters} net${msg.info.meta.step ? `, step ${msg.info.meta.step}` : ''} · ${msg.info.batch8Ms} ms / 8 positions`
      : `Model loaded · ${msg.info.batch8Ms} ms / 8 positions`;
    refresh();
    maybeEngineMove();
    if (state.mode === 'analyze') startAnalysis();
    return;
  }
  if (msg.type === 'error') { setStatus(`Engine error: ${msg.message}`, true); state.thinking = false; return; }
  if (msg.id !== state.searchId) return; // stale
  if (msg.type === 'progress' && state.analyzing) renderAnalysis(msg.info, false);
  if (msg.type === 'result') {
    if (state.analyzing) { state.analyzing = false; renderAnalysis(msg.info, true); updateAnalyzeButton(); return; }
    if (state.thinking) {
      state.thinking = false;
      state.lastInfo = msg.info;
      if (msg.info.move) {
        const u = msg.info.move;
        applyMove({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }, true);
      }
    }
  }
}

// ------------------------------------------------------------------ game state
function currentPly() { return state.view === null ? state.moves.length : state.view; }

function buildGame(ply = currentPly()) {
  const chess = new Chess(state.startFen);
  const counts = new Map();
  const bump = () => { const k = positionKey(chess, fastLegalMoves(chess)); counts.set(k, (counts.get(k) || 0) + 1); return k; };
  let key = bump();
  for (let i = 0; i < ply; i++) {
    const u = state.moves[i].uci;
    chess.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
    key = bump();
  }
  return { chess, reps: counts.get(key) };
}

function gameOverInfo(chess, reps) {
  const reason = terminalReason(chess, fastLegalMoves(chess), reps);
  if (!reason) return null;
  let result = '1/2-1/2';
  if (reason === 'checkmate') result = chess.turn() === 'w' ? '0-1' : '1-0';
  return { reason, result };
}

function applyMove(mv, byEngine = false) {
  const ply = currentPly();
  const { chess } = buildGame(ply);
  let res;
  try { res = chess.move(mv); } catch { return false; }
  state.moves = state.moves.slice(0, ply);   // making a move from an earlier position cuts the line
  state.moves.push({ uci: res.from + res.to + (res.promotion || ''), san: res.san });
  state.view = null;
  save();
  refresh();
  if (!byEngine) maybeEngineMove();
  if (state.mode === 'analyze') startAnalysis();
  return true;
}

function maybeEngineMove() {
  if (state.mode !== 'play' || !state.engineReady || state.thinking || state.view !== null) return;
  const { chess, reps } = buildGame();
  if (gameOverInfo(chess, reps)) return;
  if (chess.turn() === state.userColor) return;
  state.thinking = true;
  refresh();
  engineSearch('play', state.sims);
}

// ------------------------------------------------------------------ analysis
function startAnalysis() {
  if (!state.engineReady) return;
  engineStop();
  const { chess, reps } = buildGame();
  if (gameOverInfo(chess, reps)) { state.analyzing = false; renderAnalysis(null, true); updateAnalyzeButton(); return; }
  state.analyzing = true;
  updateAnalyzeButton();
  engineSearch('analyze', ANALYSIS_LIMIT);
}
function stopAnalysis() { if (state.analyzing) { engineStop(); state.analyzing = false; updateAnalyzeButton(); } }
function updateAnalyzeButton() {
  $('#btn-analyze').textContent = state.analyzing ? '■ Stop' : '▶ Analyze';
  $('#analysis-state').textContent = state.analyzing ? 'thinking…' : '';
}

function uciToSanLine(chess, ucis, max = 12) {
  const c = new Chess(chess.fen());
  const out = [];
  for (const u of ucis.slice(0, max)) {
    const n = c.moveNumber(), w = c.turn() === 'w';
    let r;
    try { r = c.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }); } catch { break; }
    out.push((w ? `${n}. ` : (out.length === 0 ? `${n}… ` : '')) + r.san);
  }
  return out.join(' ');
}

function whiteScore(q, turn) { const s = (q + 1) / 2; return turn === 'w' ? s : 1 - s; }

function renderAnalysis(info, final) {
  const { chess } = buildGame();
  const box = $('#analysis');
  if (!info || info.terminal || !info.moves?.length) {
    const go = gameOverInfo(chess, buildGame().reps);
    box.querySelector('.best-line').textContent = go ? `Game over: ${go.reason}` : '';
    box.querySelector('tbody').innerHTML = '';
    if (go) setEval(go.result === '1-0' ? 1 : go.result === '0-1' ? 0 : 0.5);
    return;
  }
  const turn = chess.turn();
  const ws = whiteScore(info.q, turn);
  setEval(ws);
  $('#eval-number').textContent = `White ${(100 * ws).toFixed(0)}%`;
  if (info.wdl) {
    const [w, d, l] = turn === 'w' ? info.wdl : [info.wdl[2], info.wdl[1], info.wdl[0]];
    $('#wdl').textContent = `Net: W ${(100 * w).toFixed(0)}% · D ${(100 * d).toFixed(0)}% · L ${(100 * l).toFixed(0)}% (White's view)`;
  }
  $('#nodes').textContent = `${info.nodes.toLocaleString()} nodes${info.ms ? ` · ${Math.round(info.sims / (info.ms / 1000))} sims/s` : ''}${final ? '' : ''}`;
  box.querySelector('.best-line').textContent = uciToSanLine(chess, info.pv);
  const total = info.moves.reduce((s, m) => s + m.visits, 0) || 1;
  const rows = info.moves.slice(0, 8).map((m) => {
    const san = uciToSanLine(chess, [m.uci], 1).replace(/^\d+\.+\s*|^\d+…\s*/, '');
    const win = m.q === null ? '–' : `${(100 * whiteScore(-m.q, turn === 'w' ? 'b' : 'w')).toFixed(0)}%`;
    return `<tr data-uci="${m.uci}"><td>${san}</td><td>${(100 * m.visits / total).toFixed(1)}%</td><td>${(100 * m.prior).toFixed(1)}%</td><td>${win}</td></tr>`;
  });
  box.querySelector('tbody').innerHTML = rows.join('');
  const top = info.moves[0];
  board.set({ arrows: [{ from: top.uci.slice(0, 2), to: top.uci.slice(2, 4) }] });
}

function setEval(whiteFrac) {
  $('#evalbar .fill').style.height = `${(100 * whiteFrac).toFixed(1)}%`;
}

// ------------------------------------------------------------------ rendering
const board = new Board($('#board'), {
  onMove: (mv) => applyMove(mv),
  canMove: (color) => {
    if (!state.engineReady && state.mode === 'play') return false;
    if (state.gameOver && state.view === null) return false;
    if (state.mode === 'analyze') return true;
    return !state.thinking && color === state.userColor && state.view === null;
  },
});

function setStatus(text, error = false) {
  const el = $('#status');
  el.textContent = text;
  el.classList.toggle('error', error);
}

function refresh() {
  const { chess, reps } = buildGame();
  const position = {};
  const rows = chess.board();
  rows.forEach((row) => row.forEach((p) => { if (p) position[p.square] = { type: p.type, color: p.color }; }));
  const dests = new Map();
  for (const m of chess.moves({ verbose: true })) {
    if (!dests.has(m.from)) dests.set(m.from, []);
    dests.get(m.from).push({ to: m.to, promotion: m.promotion });
  }
  const ply = currentPly();
  const last = ply > 0 ? state.moves[ply - 1].uci : null;
  let checkSquare = null;
  if (chess.inCheck()) {
    rows.forEach((row) => row.forEach((p) => { if (p && p.type === 'k' && p.color === chess.turn()) checkSquare = p.square; }));
  }
  const over = gameOverInfo(chess, reps);
  state.gameOver = state.view === null ? over : null;
  board.set({ position, dests, turn: chess.turn(), lastMove: last && { from: last.slice(0, 2), to: last.slice(2, 4) }, checkSquare, arrows: [] });

  // status line
  const side = chess.turn() === 'w' ? 'White' : 'Black';
  if (!state.engineReady) setStatus('Loading engine…');
  else if (over) {
    const res = over.result === '1/2-1/2' ? 'Draw' : over.result === '1-0' ? 'White wins' : 'Black wins';
    setStatus(`${res} — ${over.reason} (${over.result})`);
  } else if (state.view !== null) setStatus(`Viewing move ${ply} of ${state.moves.length}`);
  else if (state.thinking) setStatus('Engine is thinking…');
  else if (state.mode === 'play') setStatus(chess.turn() === state.userColor ? `Your move (${side})` : `${side} to move`);
  else setStatus(`${side} to move`);

  if (state.mode === 'play' && state.lastInfo && !state.thinking && state.view === null) {
    const ws = whiteScore(-state.lastInfo.q, chess.turn()); // q was from the engine's (previous mover's) view
    setEval(ws);
    $('#eval-number').textContent = `White ${(100 * ws).toFixed(0)}%`;
  }
  if (over) setEval(over.result === '1-0' ? 1 : over.result === '0-1' ? 0 : 0.5);

  renderMoveList();
  $('#btn-undo').disabled = state.moves.length === 0;
  document.body.dataset.mode = state.mode;
  $('#strength-label').textContent = strengthLabel(state.sims);
}

function renderMoveList() {
  const el = $('#moves');
  const parts = [];
  const startChess = new Chess(state.startFen);
  let num = startChess.moveNumber();
  let white = startChess.turn() === 'w';
  const cur = currentPly();
  if (!white) parts.push(`<span class="num">${num}.</span><span class="mv empty">…</span>`);
  state.moves.forEach((m, i) => {
    if (white) parts.push(`<span class="num">${num}.</span>`);
    parts.push(`<span class="mv${i + 1 === cur ? ' current' : ''}" data-ply="${i + 1}">${m.san}</span>`);
    if (!white) num++;
    white = !white;
  });
  if (state.gameOver) parts.push(`<span class="result">${state.gameOver.result}</span>`);
  el.innerHTML = parts.join('');
  el.querySelector('.current')?.scrollIntoView({ block: 'nearest' });
}

function strengthLabel(sims) {
  const s = STRENGTHS.find((x) => x.sims === sims);
  return s ? `${s.label} · ${sims} sim${sims > 1 ? 's' : ''}` : `${sims} sims`;
}

// ------------------------------------------------------------------ navigation & controls
function goto(ply) {
  if (state.thinking) return;
  ply = Math.max(0, Math.min(state.moves.length, ply));
  state.view = ply === state.moves.length ? null : ply;
  refresh();
  if (state.mode === 'analyze') startAnalysis();
  else maybeEngineMove();
}

function undo() {
  if (state.thinking) { engineStop(); state.thinking = false; }
  let n = 1;
  if (state.mode === 'play') {
    // take back to the last position where it was the user's turn
    const { chess } = buildGame(state.moves.length);
    n = chess.turn() === state.userColor ? 2 : 1;
  }
  state.moves = state.moves.slice(0, Math.max(0, state.moves.length - n));
  state.view = null;
  state.lastInfo = null;
  save();
  refresh();
  if (state.mode === 'analyze') startAnalysis();
  else maybeEngineMove();
}

function newGame({ color, sims, fen = START }) {
  engineStop();
  state.thinking = false;
  state.analyzing = false;
  state.startFen = fen;
  state.moves = [];
  state.view = null;
  state.lastInfo = null;
  if (color) state.userColor = color === 'random' ? (Math.random() < 0.5 ? 'w' : 'b') : color;
  if (sims) state.sims = sims;
  state.orientation = state.userColor;
  board.setOrientation(state.orientation);
  setEval(0.5);
  $('#eval-number').textContent = '';
  save();
  refresh();
  if (state.mode === 'play') maybeEngineMove(); else startAnalysis();
}

function setMode(mode) {
  if (state.mode === mode) return;
  engineStop();
  state.thinking = false;
  state.analyzing = false;
  state.mode = mode;
  document.querySelectorAll('.mode-btn').forEach((b) => b.classList.toggle('active', b.dataset.mode === mode));
  save();
  refresh();
  if (mode === 'analyze') startAnalysis();
  else { renderAnalysis(null, true); maybeEngineMove(); }
}

// ------------------------------------------------------------------ PGN / FEN
function pgnText() {
  const chess = new Chess(state.startFen);
  const engineName = `chess-ml (${state.sims} sims)`;
  if (state.mode === 'play') {
    chess.setHeader('White', state.userColor === 'w' ? 'You' : engineName);
    chess.setHeader('Black', state.userColor === 'b' ? 'You' : engineName);
  }
  chess.setHeader('Event', state.mode === 'play' ? 'Game vs chess-ml' : 'Analysis');
  chess.setHeader('Date', new Date().toISOString().slice(0, 10).replace(/-/g, '.'));
  for (const m of state.moves) chess.move({ from: m.uci.slice(0, 2), to: m.uci.slice(2, 4), promotion: m.uci[4] });
  const { chess: c2, reps } = buildGame(state.moves.length);
  const over = gameOverInfo(c2, reps);
  chess.setHeader('Result', over ? over.result : '*');
  return chess.pgn();
}

function importText(text) {
  text = text.trim();
  if (!text) return 'Paste a PGN or FEN first.';
  const looksFen = /^[rnbqkpRNBQKP1-8]+(\/[rnbqkpRNBQKP1-8]+){7}\s+[wb]\b/.test(text);
  if (looksFen) {
    try { new Chess(text); } catch (e) { return `Invalid FEN: ${e.message}`; }
    const parts = text.split(/\s+/);
    while (parts.length < 6) parts.push(['w', '-', '-', '0', '1'][parts.length - 1]);
    newGame({ fen: parts.slice(0, 6).join(' ') });
    return null;
  }
  const chess = new Chess();
  try { chess.loadPgn(text); } catch (e) { return `Could not read PGN: ${e.message}`; }
  const headers = chess.getHeaders();
  const start = headers.FEN || START;
  const history = chess.history({ verbose: true });
  newGame({ fen: start });
  state.moves = history.map((m) => ({ uci: m.from + m.to + (m.promotion || ''), san: m.san }));
  state.view = null;
  save();
  refresh();
  if (state.mode === 'analyze') startAnalysis(); else maybeEngineMove();
  return null;
}

async function copy(text, btn) {
  try { await navigator.clipboard.writeText(text); flash(btn, 'Copied ✓'); }
  catch { $('#io-text').value = text; $('#io-text').select(); flash(btn, 'Select + copy'); }
}
function flash(btn, msg) { const t = btn.textContent; btn.textContent = msg; setTimeout(() => { btn.textContent = t; }, 1200); }

// ------------------------------------------------------------------ persistence
function save() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify({
      startFen: state.startFen, moves: state.moves, mode: state.mode,
      userColor: state.userColor, sims: state.sims, orientation: board.orientation,
    }));
  } catch { /* private mode */ }
}
function load() {
  try {
    const s = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
    if (!s) return;
    new Chess(s.startFen);
    Object.assign(state, { startFen: s.startFen, moves: s.moves || [], mode: s.mode || 'play',
      userColor: s.userColor || 'w', sims: s.sims || 200 });
    buildGame(state.moves.length); // validates the moves
    board.setOrientation(s.orientation || state.userColor);
  } catch {
    Object.assign(state, { startFen: START, moves: [] });
  }
}

// ------------------------------------------------------------------ wiring
function setupUI() {
  const sel = $('#ng-strength');
  sel.innerHTML = STRENGTHS.map((s) => `<option value="${s.sims}">${s.label} — ${s.desc}</option>`).join('');
  document.querySelectorAll('.mode-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.mode === state.mode);
    b.addEventListener('click', () => setMode(b.dataset.mode));
  });
  $('#btn-new').onclick = () => { sel.value = String(state.sims); $('#newgame').showModal(); };
  $('#ng-cancel').onclick = () => $('#newgame').close();
  $('#ng-form').onsubmit = (e) => {
    e.preventDefault();
    const color = new FormData(e.target).get('color');
    $('#newgame').close();
    if (state.mode !== 'play') setMode('play');
    newGame({ color, sims: +sel.value });
  };
  $('#btn-undo').onclick = undo;
  $('#btn-flip').onclick = () => { board.flip(); save(); };
  $('#btn-io').onclick = () => { $('#io-error').textContent = ''; $('#io-text').value = ''; $('#io').showModal(); };
  $('#io-close').onclick = () => $('#io').close();
  $('#io-copy-pgn').onclick = (e) => copy(pgnText(), e.target);
  $('#io-copy-fen').onclick = (e) => copy(buildGame().chess.fen(), e.target);
  $('#io-download').onclick = () => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([pgnText()], { type: 'application/x-chess-pgn' }));
    a.download = `chess-ml-${new Date().toISOString().slice(0, 10)}.pgn`;
    a.click();
  };
  $('#io-import').onclick = () => {
    const err = importText($('#io-text').value);
    $('#io-error').textContent = err || '';
    if (!err) $('#io').close();
  };
  $('#btn-analyze').onclick = () => (state.analyzing ? stopAnalysis() : startAnalysis());
  $('#nav-first').onclick = () => goto(0);
  $('#nav-prev').onclick = () => goto(currentPly() - 1);
  $('#nav-next').onclick = () => goto(currentPly() + 1);
  $('#nav-last').onclick = () => goto(state.moves.length);
  $('#moves').onclick = (e) => { const p = e.target.dataset.ply; if (p) goto(+p); };
  $('#analysis tbody').onclick = (e) => {
    const tr = e.target.closest('tr');
    if (tr) { const u = tr.dataset.uci; applyMove({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] }); }
  };
  document.addEventListener('keydown', (e) => {
    if (e.target.closest('textarea, input, select, dialog')) return;
    if (e.key === 'ArrowLeft') goto(currentPly() - 1);
    if (e.key === 'ArrowRight') goto(currentPly() + 1);
    if (e.key === 'f') board.flip();
  });
}

load();
setupUI();
refresh();

if ('serviceWorker' in navigator && location.protocol !== 'file:') {
  navigator.serviceWorker.register('sw.js').catch(() => {});
}

// for automated tests
window.__chessml = { state, applyMove, newGame, setMode, importText, pgnText, buildGame, undo, goto };
