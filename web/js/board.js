// Chessboard view: drag-and-drop + tap-to-move (mouse and touch via Pointer Events),
// legal-move dots, last-move / check / selection highlights, promotion picker, arrows.
const FILES = 'abcdefgh';
const PROMO_PIECES = ['q', 'n', 'r', 'b'];
const DRAG_THRESHOLD = 6; // px before a press becomes a drag

export class Board {
  /**
   * el: container element. opts.onMove({from, to, promotion}) is called for user moves;
   * opts.canMove(color) says whether the user may move pieces of that colour right now.
   */
  constructor(el, opts) {
    this.el = el;
    this.opts = opts;
    this.orientation = 'w';
    this.position = {};     // square -> {type, color}
    this.dests = new Map(); // from -> [{to, promotion}]
    this.selected = null;
    this.lastMove = null;
    this.checkSquare = null;
    this.arrows = [];
    this.turn = 'w';
    this._build();
  }

  _build() {
    this.el.classList.add('board');
    this.el.innerHTML = '';
    this.squaresEl = document.createElement('div');
    this.squaresEl.className = 'squares';
    this.el.appendChild(this.squaresEl);
    this.svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    this.svg.setAttribute('viewBox', '0 0 8 8');
    this.svg.classList.add('arrows');
    this.el.appendChild(this.svg);
    this.promoEl = document.createElement('div');
    this.promoEl.className = 'promo hidden';
    this.el.appendChild(this.promoEl);
    this.el.addEventListener('pointerdown', (e) => this._down(e));
    window.addEventListener('pointermove', (e) => this._move(e), { passive: false });
    window.addEventListener('pointerup', (e) => this._up(e));
    window.addEventListener('pointercancel', () => this._cancelDrag());
    this.el.addEventListener('contextmenu', (e) => e.preventDefault());
    this.render();
  }

  set({ position, dests, lastMove, checkSquare, turn, arrows }) {
    if (position) this.position = position;
    if (dests) this.dests = dests;
    if (lastMove !== undefined) this.lastMove = lastMove;
    if (checkSquare !== undefined) this.checkSquare = checkSquare;
    if (turn) this.turn = turn;
    if (arrows) this.arrows = arrows;
    if (this.selected && !this.dests.has(this.selected)) this.selected = null;
    this.render();
  }

  flip() { this.orientation = this.orientation === 'w' ? 'b' : 'w'; this.render(); }
  setOrientation(c) { this.orientation = c; this.render(); }

  _squareAt(x, y) {
    const r = this.squaresEl.getBoundingClientRect();
    const c = Math.floor(((x - r.left) / r.width) * 8);
    const rw = Math.floor(((y - r.top) / r.height) * 8);
    if (c < 0 || c > 7 || rw < 0 || rw > 7) return null;
    return this.orientation === 'w' ? FILES[c] + (8 - rw) : FILES[7 - c] + (rw + 1);
  }

  _xy(square) { // top-left cell coordinates (0..7) for the current orientation
    const f = FILES.indexOf(square[0]), r = +square[1] - 1;
    return this.orientation === 'w' ? [f, 7 - r] : [7 - f, r];
  }

  render() {
    const frag = document.createDocumentFragment();
    const targets = new Set((this.dests.get(this.selected) || []).map((d) => d.to));
    for (let row = 0; row < 8; row++) {
      for (let col = 0; col < 8; col++) {
        const sq = this.orientation === 'w' ? FILES[col] + (8 - row) : FILES[7 - col] + (row + 1);
        const div = document.createElement('div');
        const light = (FILES.indexOf(sq[0]) + +sq[1]) % 2 === 1;
        div.className = 'sq ' + (light ? 'light' : 'dark');
        div.dataset.square = sq;
        if (this.lastMove && (this.lastMove.from === sq || this.lastMove.to === sq)) div.classList.add('last');
        if (this.selected === sq) div.classList.add('selected');
        if (this.checkSquare === sq) div.classList.add('check');
        const piece = this.position[sq];
        if (targets.has(sq)) div.classList.add(piece ? 'capture-dest' : 'dest');
        if (piece) {
          const img = document.createElement('img');
          img.src = `pieces/${piece.color}${piece.type.toUpperCase()}.svg`;
          img.alt = piece.color + piece.type;
          img.draggable = false;
          img.className = 'piece';
          div.appendChild(img);
        }
        if (col === 0) div.insertAdjacentHTML('beforeend', `<span class="coord rank">${sq[1]}</span>`);
        if (row === 7) div.insertAdjacentHTML('beforeend', `<span class="coord file">${sq[0]}</span>`);
        frag.appendChild(div);
      }
    }
    this.squaresEl.replaceChildren(frag);
    this._renderArrows();
  }

  _renderArrows() {
    const parts = [];
    for (const a of this.arrows) {
      const [x1, y1] = this._xy(a.from), [x2, y2] = this._xy(a.to);
      const sx = x1 + 0.5, sy = y1 + 0.5, ex = x2 + 0.5, ey = y2 + 0.5;
      const len = Math.hypot(ex - sx, ey - sy), ux = (ex - sx) / len, uy = (ey - sy) / len;
      const w = a.width || 0.16, head = 0.38;
      const bx = ex - ux * head, by = ey - uy * head;
      const px = -uy, py = ux;
      const op = a.opacity ?? 0.8;
      parts.push(`<line x1="${sx}" y1="${sy}" x2="${bx}" y2="${by}" stroke="${a.color || '#15781B'}" stroke-width="${w}" stroke-linecap="round" opacity="${op}"/>`);
      parts.push(`<polygon points="${ex},${ey} ${bx + px * w * 1.6},${by + py * w * 1.6} ${bx - px * w * 1.6},${by - py * w * 1.6}" fill="${a.color || '#15781B'}" opacity="${op}"/>`);
    }
    this.svg.innerHTML = parts.join('');
  }

  _canPick(sq) {
    const p = this.position[sq];
    return p && p.color === this.turn && this.opts.canMove(p.color) && this.dests.has(sq);
  }

  _down(e) {
    if (e.button !== undefined && e.button !== 0) return;
    if (!this.promoEl.classList.contains('hidden')) return;
    const sq = this._squareAt(e.clientX, e.clientY);
    if (!sq) return;
    e.preventDefault();
    // tap on a destination of the current selection -> move
    if (this.selected && (this.dests.get(this.selected) || []).some((d) => d.to === sq)) {
      this._tryMove(this.selected, sq);
      return;
    }
    if (this._canPick(sq)) {
      this.selected = sq;
      this.press = { sq, x: e.clientX, y: e.clientY, id: e.pointerId, dragging: false };
      this.render();
    } else if (this.selected) {
      this.selected = null;
      this.render();
    }
  }

  _move(e) {
    const p = this.press;
    if (!p || p.id !== e.pointerId) return;
    if (!p.dragging) {
      if (Math.hypot(e.clientX - p.x, e.clientY - p.y) < DRAG_THRESHOLD) return;
      p.dragging = true;
      const cell = this.squaresEl.querySelector(`[data-square="${p.sq}"]`);
      const img = cell && cell.querySelector('img.piece');
      if (!img) { this.press = null; return; }
      img.classList.add('ghost');
      const size = cell.getBoundingClientRect().width;
      const g = img.cloneNode();
      g.classList.remove('ghost');
      g.classList.add('dragging');
      g.style.width = g.style.height = size + 'px';
      document.body.appendChild(g);
      p.ghost = g; p.size = size;
    }
    e.preventDefault();
    p.ghost.style.transform = `translate(${e.clientX - p.size / 2}px, ${e.clientY - p.size / 2}px) scale(1.12)`;
    const over = this._squareAt(e.clientX, e.clientY);
    this.squaresEl.querySelectorAll('.hover').forEach((n) => n.classList.remove('hover'));
    if (over) this.squaresEl.querySelector(`[data-square="${over}"]`)?.classList.add('hover');
  }

  _up(e) {
    const p = this.press;
    if (!p || p.id !== e.pointerId) return;
    this.press = null;
    if (!p.dragging) return; // a tap: selection already handled in _down
    p.ghost.remove();
    const to = this._squareAt(e.clientX, e.clientY);
    if (to && to !== p.sq && (this.dests.get(p.sq) || []).some((d) => d.to === to)) {
      this._tryMove(p.sq, to);
    } else {
      this.render(); // snap back; keep selection so a tap can finish the move
    }
  }

  _cancelDrag() {
    if (this.press?.ghost) this.press.ghost.remove();
    this.press = null;
    this.render();
  }

  _tryMove(from, to) {
    const options = (this.dests.get(from) || []).filter((d) => d.to === to);
    this.selected = null;
    if (options.some((d) => d.promotion)) {
      this._showPromotion(from, to);
      return;
    }
    this.opts.onMove({ from, to });
  }

  _showPromotion(from, to) {
    const color = this.position[from].color;
    const [x, y] = this._xy(to);
    const down = y !== 0; // picker grows away from the edge
    this.promoEl.innerHTML = '';
    PROMO_PIECES.forEach((t, i) => {
      const b = document.createElement('button');
      b.className = 'promo-choice';
      b.style.left = `${x * 12.5}%`;
      b.style.top = `${(down ? y - i : y + i) * 12.5}%`;
      b.innerHTML = `<img src="pieces/${color}${t.toUpperCase()}.svg" alt="${t}">`;
      b.addEventListener('pointerdown', (e) => {
        e.stopPropagation(); e.preventDefault();
        this._hidePromotion();
        this.opts.onMove({ from, to, promotion: t });
      });
      this.promoEl.appendChild(b);
    });
    this.promoEl.onpointerdown = (e) => { e.stopPropagation(); this._hidePromotion(); this.render(); };
    this.promoEl.classList.remove('hidden');
  }

  _hidePromotion() { this.promoEl.classList.add('hidden'); this.promoEl.innerHTML = ''; }
}
