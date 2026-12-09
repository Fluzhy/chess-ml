// End-to-end test of the web app in headless Chromium (desktop mouse + iPhone touch emulation).
//   python -m http.server 8765 --directory web &     then:   node tests/web/e2e.cjs [url] [screenshot-dir]
const { chromium, devices } = require('playwright');
const assert = require('assert');

const URL_ = process.argv[2] || 'http://localhost:8765/';
const SHOTS = process.argv[3] || null;
const results = [];
const check = async (name, fn) => {
  try { await fn(); results.push(['ok', name]); console.log(`ok   ${name}`); }
  catch (e) { results.push(['FAIL', name, e]); console.log(`FAIL ${name}\n     ${e.message.split('\n')[0]}`); }
};

const S = (page) => page.evaluate(() => {
  const s = window.__chessml.state;
  return { moves: s.moves.map((m) => m.uci), sans: s.moves.map((m) => m.san), thinking: s.thinking, analyzing: s.analyzing, mode: s.mode, userColor: s.userColor };
});
const waitReady = (page) => page.waitForFunction(() => window.__chessml && window.__chessml.state.engineReady, null, { timeout: 60000 });
const waitMoves = (page, n) => page.waitForFunction((n) => window.__chessml.state.moves.length >= n && !window.__chessml.state.thinking, n, { timeout: 60000 });
async function squareCenter(page, sq) {
  const box = await page.locator(`#board [data-square="${sq}"]`).boundingBox();
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

async function desktop(browser) {
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 860 } });
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(URL_);
  await check('desktop: engine loads in worker', () => waitReady(page));
  await page.evaluate(() => { localStorage.clear(); window.__chessml.setMode('play'); window.__chessml.newGame({ color: 'w', sims: 16 }); });

  await check('click-to-move e2-e4, engine replies', async () => {
    await page.click('#board [data-square="e2"]');
    assert.equal(await page.locator('#board .sq.dest').count(), 2, 'e2 should show 2 destination dots');
    await page.click('#board [data-square="e4"]');
    await waitMoves(page, 2);
    const s = await S(page);
    assert.equal(s.moves[0], 'e2e4');
    assert.equal(s.moves.length, 2);
    assert.equal(await page.locator('#board .sq.last').count(), 2, 'last move highlighted');
  });

  await check('drag-and-drop g1-f3 (mouse)', async () => {
    const a = await squareCenter(page, 'g1'), b = await squareCenter(page, 'f3');
    await page.mouse.move(a.x, a.y); await page.mouse.down();
    await page.mouse.move((a.x + b.x) / 2, (a.y + b.y) / 2, { steps: 5 });
    await page.mouse.move(b.x, b.y, { steps: 5 }); await page.mouse.up();
    await waitMoves(page, 4);
    assert.equal((await S(page)).moves[2], 'g1f3');
  });

  await check('illegal drop snaps back', async () => {
    const a = await squareCenter(page, 'a2'), b = await squareCenter(page, 'a6');
    await page.mouse.move(a.x, a.y); await page.mouse.down();
    await page.mouse.move(b.x, b.y, { steps: 8 }); await page.mouse.up();
    assert.equal((await S(page)).moves.length, 4);
    assert.equal(await page.locator('#board [data-square="a2"] img').count(), 1);
  });

  await check('undo takes back user move + engine reply', async () => {
    await page.click('#btn-undo');
    const s = await S(page);
    assert.equal(s.moves.length, 2);
  });

  await check('move list + navigation', async () => {
    assert.equal(await page.locator('#moves .mv').count(), 2);
    await page.click('#nav-first');
    assert.match(await page.textContent('#status'), /Viewing move 0/);
    await page.click('#nav-last');
    assert.doesNotMatch(await page.textContent('#status'), /Viewing/);
  });

  await check('flip board', async () => {
    const first = await page.locator('#board .sq').first().getAttribute('data-square');
    await page.click('#btn-flip');
    const after = await page.locator('#board .sq').first().getAttribute('data-square');
    assert.equal(first, 'a8'); assert.equal(after, 'h1');
    await page.click('#btn-flip');
  });

  await check('PGN export/import round-trip', async () => {
    const pgn = await page.evaluate(() => window.__chessml.pgnText());
    assert.match(pgn, /1\. e4/);
    await page.click('#btn-io');
    await page.fill('#io-text', '1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7');
    await page.evaluate(() => window.__chessml.setMode('analyze'));
    await page.click('#io-import');
    const s = await S(page);
    assert.equal(s.moves.length, 10);
    assert.equal(s.sans[8], 'O-O');
  });

  await check('analysis: eval, top moves with probabilities, best line', async () => {
    await page.waitForFunction(() => document.querySelectorAll('#analysis tbody tr').length > 0 &&
      document.querySelector('#analysis .best-line').textContent.length > 0, null, { timeout: 30000 });
    await page.waitForTimeout(1500);
    const rows = await page.locator('#analysis tbody tr').count();
    assert.ok(rows >= 3, `top moves rows ${rows}`);
    assert.match(await page.textContent('#eval-number'), /White \d+%/);
    assert.match(await page.textContent('#nodes'), /nodes/);
    assert.ok(await page.locator('#board svg.arrows polygon').count() >= 1, 'best-move arrow');
    if (SHOTS) await page.screenshot({ path: `${SHOTS}/desktop-analysis.png` });
    await page.click('#btn-analyze'); // stop
    await page.waitForFunction(() => !window.__chessml.state.analyzing, null, { timeout: 10000 });
  });

  await check('FEN import + promotion picker (under-promotion to knight)', async () => {
    await page.evaluate(() => window.__chessml.importText('8/P7/8/8/8/8/k7/4K3 w - - 0 1'));
    await page.evaluate(() => window.__chessml.setMode('analyze'));
    await page.click('#btn-analyze'); // ensure stopped state toggling works
    await page.click('#board [data-square="a7"]');
    await page.click('#board [data-square="a8"]');
    assert.equal(await page.locator('.promo-choice').count(), 4);
    await page.locator('.promo-choice img[alt="n"]').click();
    const s = await S(page);
    assert.equal(s.moves[0], 'a7a8n');
    assert.equal(s.sans[0], 'a8=N');
  });

  await check('checkmate + threefold repetition detection', async () => {
    await page.evaluate(() => window.__chessml.importText('1. f3 e5 2. g4 Qh4#'));
    assert.match(await page.textContent('#status'), /Black wins — checkmate/);
    assert.equal(await page.locator('#board .sq.check').count(), 1);
    await page.evaluate(() => window.__chessml.importText('1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6 4. Ng1 Ng8'));
    assert.match(await page.textContent('#status'), /Draw — threefold repetition/);
  });

  await check('state survives reload (localStorage)', async () => {
    await page.reload();
    await waitReady(page);
    assert.equal((await S(page)).moves.length, 8);
  });

  await check('offline: service worker serves app + model', async () => {
    await page.evaluate(() => navigator.serviceWorker.ready);
    await page.waitForFunction(async () => (await caches.keys()).length > 0 &&
      !!(await (await caches.open((await caches.keys())[0])).match('model/model.onnx')), null, { timeout: 30000 });
    await ctx.setOffline(true);
    await page.reload();
    await waitReady(page);
    await ctx.setOffline(false);
  });

  await check('no console errors', () => assert.deepEqual(errors.filter((e) => !/favicon/.test(e)), []));
  await ctx.close();
}

async function iphone(browser) {
  const ctx = await browser.newContext({ ...devices['iPhone 13'] });
  const page = await ctx.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto(URL_);
  await check('iPhone: engine loads', () => waitReady(page));
  await page.evaluate(() => { localStorage.clear(); window.__chessml.setMode('play'); window.__chessml.newGame({ color: 'w', sims: 16 }); });

  await check('iPhone: layout fits the screen (no horizontal scroll), board is square', async () => {
    const m = await page.evaluate(() => ({ sw: document.documentElement.scrollWidth, w: innerWidth,
      b: document.querySelector('#board').getBoundingClientRect() }));
    assert.ok(m.sw <= m.w, `scrollWidth ${m.sw} > ${m.w}`);
    assert.ok(Math.abs(m.b.width - m.b.height) < 1 && m.b.width > 300, `board ${m.b.width}x${m.b.height}`);
  });

  await check('iPhone: tap-to-move d2-d4', async () => {
    await page.tap('#board [data-square="d2"]');
    await page.tap('#board [data-square="d4"]');
    await waitMoves(page, 2);
    assert.equal((await S(page)).moves[0], 'd2d4');
  });

  await check('iPhone: touch drag c2-c4', async () => {
    const cdp = await ctx.newCDPSession(page);
    const a = await squareCenter(page, 'c2'), b = await squareCenter(page, 'c4');
    const tp = (p) => [{ x: p.x, y: p.y, id: 1 }];
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: tp(a) });
    for (let i = 1; i <= 8; i++) {
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: tp({ x: a.x + (b.x - a.x) * i / 8, y: a.y + (b.y - a.y) * i / 8 }) });
    }
    await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    await waitMoves(page, 4);
    assert.equal((await S(page)).moves[2], 'c2c4');
  });

  if (SHOTS) {
    await page.screenshot({ path: `${SHOTS}/iphone-play.png` });
    await page.evaluate(() => window.__chessml.setMode('analyze'));
    await page.waitForFunction(() => document.querySelectorAll('#analysis tbody tr').length > 0, null, { timeout: 30000 });
    await page.waitForTimeout(2000);
    await page.screenshot({ path: `${SHOTS}/iphone-analysis.png`, fullPage: true });
    await page.click('#btn-new');
    await page.screenshot({ path: `${SHOTS}/iphone-newgame.png` });
  }
  await check('iPhone: no page errors', () => assert.deepEqual(errors, []));
  await ctx.close();
}

(async () => {
  const browser = await chromium.launch();
  try { await desktop(browser); await iphone(browser); } finally { await browser.close(); }
  const failed = results.filter((r) => r[0] !== 'ok');
  console.log(`\n${results.length - failed.length}/${results.length} passed`);
  process.exit(failed.length ? 1 : 0);
})();
