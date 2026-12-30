// Shared by the made-up games: a canvas, keys, mouse, and the three pages every game has (menu, play, game over).
const c = document.createElement('canvas'), x = c.getContext('2d'), W = c.width = 800, H = c.height = 600; document.body.style.margin = 0; document.body.append(c);
const keys = {}, mouse = {x: 400, y: 300, down: false}, R = Math.random, rnd = (a, b) => a + R() * (b - a);
let page = 'menu', frame = 0, since = 0, G = {}; window.best = 0; window.all = 0;
const text = (s, X, Y, size = 24, color = '#fff', align = 'left', font = opt.font || 'sans-serif') => { x.font = `${size}px ${font}`; x.fillStyle = color; x.textAlign = align; x.fillText(s, X, Y); };
const box = (X, Y, w, h, color) => { x.fillStyle = color; x.fillRect(X, Y, w, h); }, disc = (X, Y, r, color) => { x.fillStyle = color; x.beginPath(); x.arc(X, Y, r, 0, 7); x.fill(); };
const button = (s, X, Y, w = 200, h = 54) => { box(X - w / 2, Y - h / 2, w, h, opt.button || '#2a7'); text(s, X, Y + 9, 26, '#fff', 'center'); }, over = (X, Y, w = 200, h = 54) => Math.abs(mouse.x - X) < w / 2 && Math.abs(mouse.y - Y) < h / 2;
const begin = () => { G = {score: 0, t: 0}; page = 'play'; since = 0; opt.start(G); }, end = () => { page = 'over'; since = 0; }, add = n => { G.score += n; all += n; best = Math.max(best, G.score); };
const stars = Array.from({length: 40}, () => [R() * W, R() * H, rnd(1, 4)]);
addEventListener('keydown', e => { if (e.repeat) return; keys[e.key.toLowerCase()] = true; if (page != 'play') { if (since > 20 && (page == 'menu' ? opt.go : opt.again || opt.go || []).includes(e.key.toLowerCase())) begin(); } else opt.key && opt.key(e.key.toLowerCase(), G); e.preventDefault(); });
addEventListener('keyup', e => { keys[e.key.toLowerCase()] = false; });
addEventListener('mousemove', e => { mouse.x = e.clientX; mouse.y = e.clientY; });
addEventListener('mousedown', () => { mouse.down = true; if (page == 'play') opt.click && opt.click(G); else { const b = page == 'menu' ? opt.play : opt.retry; if (b && over(b[1], b[2])) begin(); } });
addEventListener('mouseup', () => { mouse.down = false; if (page == 'play') opt.up && opt.up(G); });
const loop = () => { frame++; since++; box(0, 0, W, H, opt.back || '#123');
  if (page == 'play') { G.t += 1 / 60; opt.step(G); (opt.hud || (G => text('Score: ' + G.score, 16, 34)))(G); }
  else { for (const s of stars) { s[1] = (s[1] + s[2]) % H; box(s[0], s[1], 3, 3, '#789'); }                      // menus here never stand still
    if (page == 'menu') { text(opt.title, 400, 200, 54, '#fd4', 'center'); text(opt.hint || '', 400, 480, 20, '#ccc', 'center'); if (opt.play) button(...opt.play); }
    else { text(opt.lost || 'GAME OVER', 400, 220, 56, '#f66', 'center'); text('Score ' + G.score, 400, 280, 28, '#fff', 'center'); text(opt.more || '', 400, 480, 20, '#ccc', 'center'); if (opt.retry) button(...opt.retry); } }
  requestAnimationFrame(loop); };
setTimeout(loop, 50);
