/* Roadster 4 vòi — giao diện: vẽ, kéo đặt xe, van thủ công, chạy mạng DQN đã train offline,
 * hiển thị tham số huấn luyện, kiểm tra 100 lượt. Không có bộ điều khiển viết tay. */
(() => {
  'use strict';
  const C = window.RoadsterCore, { clamp, wrap } = C;
  const $ = id => document.getElementById(id), c = $('scene'), ctx = c.getContext('2d');
  const jets = C.JETS;
  const ACTIONS = Array.from({ length: 16 }, (_, m) => [0, 1, 2, 3].filter(i => m & (1 << i)));
  const valveCode = m => jets.map((_, i) => (m >> i) & 1).join(' ');
  const fmt = (v, d = 2) => (v == null || !Number.isFinite(+v)) ? '—' : (+v).toLocaleString('vi-VN', { maximumFractionDigits: d, minimumFractionDigits: 0 });

  let model = null, net = null;
  let s, run = false, ended = false, drag = false, acc = 0, last = 0, W, H, scale, originX, ground;
  let active = Array(4).fill(false), manual = Array(4).fill(false), startX = 0;
  let dragMode = 'move', rotationOffset = 0, dragOffset = { x: 0, y: 0 }, impact = null;
  let sub = 0, decision = null, lastPass = null, lastAction = 0, lastBreak = null, epReturn = 0, evaluating = false, displayAt = 0, trail = [];

  // ------------------------------------------------------------------ trạng thái
  function reset() {
    run = false; ended = false; acc = 0; sub = 0; decision = null; impact = null; epReturn = 0; trail = [];
    s = C.makeState(startX, +$('height').value, +$('angle').value * Math.PI / 180);
    $('height').value = s.y.toFixed(1);
    manual.fill(false); active.fill(false);
    $('status').textContent = 'Sẵn sàng · kéo xe để đặt vị trí';
    $('result').textContent = s.flipReq
      ? 'Trọng tâm ≥ ' + C.H_FLIP + ' m: mạng phải lộn một vòng rồi đáp an toàn trong ' + C.T_MAX_FLIP + ' s.'
      : 'Dưới ' + C.H_FLIP + ' m: chỉ cần đáp an toàn trong ' + C.T_MAX + ' s. Nhấn Thả xe để thử.';
    $('pause').textContent = 'Tạm dừng'; sync();
  }
  function sync() {
    active.forEach((v, i) => { const b = $('v' + i); b.classList.toggle('on', v); b.setAttribute('aria-pressed', String(v)); b.disabled = ended; });
    $('pause').disabled = ended || (s.time === 0 && !run);
    $('angleLabel').textContent = $('angle').value + '°';
    $('heightLabel').textContent = (+$('height').value).toFixed(1) + ' m';
  }
  jets.forEach((j, i) => {
    const b = document.createElement('button'); b.id = 'v' + i; b.textContent = 'V' + (i + 1); b.setAttribute('aria-label', 'Bật tắt vòi ' + (i + 1));
    b.onclick = () => { if (ended) return; if ($('mode').value !== 'manual') { manual = [...active]; $('mode').value = 'manual'; } manual[i] = !manual[i]; active = [...manual]; $('status').textContent = run ? 'Thủ công · đang mô phỏng' : 'Xem trước van · chưa tác dụng lực'; sync(); };
    $('valves').append(b);
    const f = C.JET_FORCE[i];
    $('positions').insertAdjacentHTML('beforeend', `<tr><td><b>V${i + 1}</b></td><td>(${j[0].toFixed(1)}; ${j[1].toFixed(2)})</td><td>${i < 2 ? '↑ 9.000 N' : i < 3 ? '→ 6.000 N' : '← 6.000 N'} / ${((j[0] * j[3] - j[1] * j[2]) * f).toFixed(0)} N·m</td></tr>`);
  });

  // ---------------------------------------------------- vòng mô phỏng 120 Hz
  function chooseValves() {
    const mode = $('mode').value;
    if (mode === 'manual') return [...manual];
    if (mode === 'free' || !net) return [false, false, false, false];
    lastPass = net.forward(C.obs(s)); lastAction = argmax(lastPass.q);
    return C.actionValves(lastAction);
  }
  function argmax(q) { let b = 0; for (let i = 1; i < q.length; i++) if (q[i] > q[b]) b = i; return b; }

  function step() {
    if (sub === 0) { // đầu một quyết định 0,1 s — giống decisionStep trong lõi
      decision = { phi0: C.potential(s), q0: s.q, t0: s.time };
      active = chooseValves();
    } else if ($('mode').value === 'manual') active = [...manual];
    if (s.q <= 0) active.fill(false);
    C.integrate(s, active);
    sub = (sub + 1) % C.SUBSTEPS;
    if (sub % 3 === 0) { trail.push({ x: s.x, y: s.y }); if (trail.length > 240) trail.shift(); }
    const end = C.checkEnd(s);
    if (end && end.collision) s.y -= end.low;
    if (sub === 0 || end) {
      lastBreak = C.rewardOf(s, end, decision.q0, decision.t0);
      lastBreak.shaping = (model?.train?.gamma ?? .99) * (end ? 0 : C.potential(s)) - decision.phi0;
      epReturn += lastBreak.total;
      sub = 0;
    }
    if (end) finishEpisode(end);
    sync();
  }
  function finishEpisode(end) {
    run = false; ended = true; active.fill(false);
    const ang = wrap(s.a) * 180 / Math.PI, base = `vᵧ = ${fmt(end.impact?.vy ?? s.vy)} m/s · vₓ = ${fmt(end.impact?.vx ?? s.vx)} m/s · góc = ${fmt(ang, 1)}° · ω = ${fmt(end.impact?.w ?? s.w)} rad/s · ${fmt(s.time, 2)} s · reward ${fmt(epReturn, 1)}`;
    let title, detail;
    if (end.collision) {
      const p = C.contacts(s).reduce((a, q) => q.y < a.y ? q : a);
      impact = { x: p.x, time: performance.now(), safe: end.safe };
      if (end.safe && s.flipReq && !s.flipDone) { title = 'Đáp an toàn nhưng chưa lộn vòng'; detail = 'Thả từ ≥ ' + C.H_FLIP + ' m bắt buộc lộn 1 vòng. ' + base; }
      else if (end.safe) { title = s.flipReq ? 'Lộn vòng & đáp an toàn' : 'Đáp an toàn'; detail = base; }
      else { title = 'Va chạm · chưa đạt'; detail = base; }
      s.vx = s.vy = s.w = 0;
    } else {
      title = 'Kết thúc lần thử';
      detail = end.exit === 'too_high' ? 'Xe bay quá cao: trọng tâm vượt ' + C.CEILING + ' m.' : end.exit === 'outside' ? 'Xe ra khỏi khu vực: trọng tâm vượt biên ngang ±' + C.HALF_WIDTH + ' m.' : 'Vượt giới hạn ' + C.limit(s) + ' giây chưa đáp.';
    }
    $('status').textContent = title; $('result').textContent = title + '. ' + detail;
  }

  // --------------------------------------------------------------------- vẽ
  function point(x, y) { return { x: s.x + Math.cos(s.a) * x - Math.sin(s.a) * y, y: s.y + Math.sin(s.a) * x + Math.cos(s.a) * y }; }
  function screen(p) { return { x: originX + p.x * scale, y: ground - p.y * scale }; }
  function line(x, y, X, Y, color, width = 1) { ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(X, Y); ctx.stroke(); }
  // Chỉ là hiệu ứng khí thoát; không ảnh hưởng lực/vật lý.
  function drawThruster(x, y, dx, dy, i) {
    ctx.save(); ctx.translate(x, -y); ctx.rotate(Math.atan2(dy, -dx));
    const now = performance.now() / 1000, on = active[i], L = i < 2 ? 2.7 : 3.7;
    if (on) {
      for (let k = 0; k < 42; k++) {
        const u = (now * (i < 2 ? 3.8 : 4.6) + k / 42 + i * .173) % 1, spread = .03 + .42 * u, xx = .14 + u * L;
        const yy = Math.sin(k * 17.13 + i * 3.7 + now * 4) * spread, rad = .045 + .22 * u;
        const mist = ctx.createRadialGradient(xx, yy, 0, xx, yy, rad * 1.9), alpha = (.60 + .12 * Math.sin(k * 7)) * (1 - u) ** 1.3;
        mist.addColorStop(0, `rgba(220,242,245,${alpha})`); mist.addColorStop(.45, `rgba(173,219,227,${alpha * .55})`); mist.addColorStop(1, 'rgba(173,219,227,0)');
        ctx.fillStyle = mist; ctx.beginPath(); ctx.ellipse(xx, yy, rad * 2.1, rad * 1.5, Math.sin(k) * .3, 0, Math.PI * 2); ctx.fill();
      }
      ctx.lineCap = 'round';
      for (let k = 0; k < 18; k++) {
        const u = (now * 5.5 + k / 18 + i * .11) % 1, xx = .16 + u * L, yy = Math.sin(k * 6.7 + i) * (.02 + .28 * u);
        ctx.strokeStyle = `rgba(212,245,249,${.8 * (1 - u) ** 1.4})`; ctx.lineWidth = .009 + .012 * (1 - u);
        ctx.beginPath(); ctx.moveTo(xx, yy); ctx.quadraticCurveTo(xx + .08, yy + .025 * Math.sin(now * 12 + k), xx + .12 + .12 * u, yy + .035 * Math.sin(k)); ctx.stroke();
      }
      for (let k = 0; k < 4; k++) {
        const u = (now * 1.9 + k / 4 + i * .1) % 1;
        ctx.strokeStyle = `rgba(182,230,240,${.25 * (1 - u) ** 2})`; ctx.lineWidth = .012;
        ctx.beginPath(); ctx.ellipse(.18 + u * .85, 0, .025 + .035 * u, .065 + .055 * u, 0, -1.35, 1.35); ctx.stroke();
      }
      const core = ctx.createLinearGradient(.05, 0, .65, 0);
      core.addColorStop(0, 'rgba(232,255,255,.9)'); core.addColorStop(.4, 'rgba(188,235,242,.45)'); core.addColorStop(1, 'rgba(188,235,242,0)');
      ctx.strokeStyle = core; ctx.lineWidth = .065; ctx.beginPath(); ctx.moveTo(.055, 0); ctx.lineTo(.65, 0); ctx.stroke();
    }
    const metal = ctx.createLinearGradient(0, -.12, 0, .12);
    metal.addColorStop(0, '#cbd8df'); metal.addColorStop(.3, '#637e8c'); metal.addColorStop(.55, '#273d49'); metal.addColorStop(.85, '#a8b9c3'); metal.addColorStop(1, '#4a6572');
    ctx.fillStyle = '#233744'; ctx.fillRect(-.105, -.12, .10, .24);
    ctx.fillStyle = metal; ctx.beginPath(); ctx.moveTo(-.07, -.065); ctx.lineTo(.09, -.105); ctx.lineTo(.09, .105); ctx.lineTo(-.07, .065); ctx.closePath(); ctx.fill();
    ctx.strokeStyle = '#b7cbd5'; ctx.lineWidth = .018; ctx.beginPath(); ctx.ellipse(.09, 0, .028, .105, 0, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = on ? '#bde5e9' : '#081820'; ctx.beginPath(); ctx.ellipse(.09, 0, .015, .077, 0, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
    if (on && $('forces').checked) {
      ctx.strokeStyle = '#ffd16c'; ctx.lineWidth = .035; ctx.beginPath(); ctx.moveTo(x, -y); ctx.lineTo(x + dx * .85, -y - dy * .85); ctx.stroke();
      const ax = x + dx * .85, ay = -y - dy * .85; ctx.fillStyle = '#ffd16c'; ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(ax - dx * .17 + dy * .09, ay + dy * .17 + dx * .09); ctx.lineTo(ax - dx * .17 - dy * .09, ay + dy * .17 - dx * .09); ctx.closePath(); ctx.fill();
    }
  }
  function draw() {
    const r = c.getBoundingClientRect(), d = devicePixelRatio || 1;
    if (c.width !== Math.round(r.width * d) || c.height !== Math.round(r.height * d)) { c.width = Math.round(r.width * d); c.height = Math.round(r.height * d); }
    W = r.width; H = r.height; ctx.setTransform(d, 0, 0, d, 0, 0);
    scale = Math.min(W / (W < 650 ? 30 : 46), (H - 80) / 28);
    const viewHalf = W / (2 * scale), cameraLimit = Math.max(0, C.HALF_WIDTH + 3 - viewHalf);
    originX = W / 2 - clamp(s.x, -cameraLimit, cameraLimit) * scale; ground = H - 42;
    ctx.fillStyle = '#102331'; ctx.fillRect(0, 0, W, H); ctx.font = '11px system-ui';
    for (let h = 0; h <= 24; h += 2) { const y = ground - h * scale; line(0, y, W, y, '#203a49'); ctx.fillStyle = '#6f919f'; ctx.fillText(h + ' m', 12, y - 6); }
    for (let x = -C.HALF_WIDTH - 2; x <= C.HALF_WIDTH + 2; x += 2) line(originX + x * scale, 0, originX + x * scale, ground, '#19333f');
    // Ngưỡng bắt buộc lộn vòng (độ cao trọng tâm lúc thả)
    const fy = ground - C.H_FLIP * scale;
    ctx.save(); ctx.setLineDash([7, 6]); line(0, fy, W, fy, s.flipReq ? '#ffd16c' : '#8a7a4c', 1.5); ctx.restore();
    ctx.fillStyle = s.flipReq ? '#ffd16c' : '#a8956a'; ctx.fillText('NGƯỠNG LỘN VÒNG · thả từ ≥ ' + C.H_FLIP + ' m', W - 210, fy - 7);
    ctx.fillStyle = '#1c3942'; ctx.fillRect(0, ground, W, 42); line(0, ground, W, ground, '#73b5ae', 2);
    line(originX - C.ZONE * scale, ground, originX + C.ZONE * scale, ground, '#45dfc2', 4);
    ctx.fillStyle = '#8ab9bc'; ctx.fillText('VÙNG ĐÁP / x = 0', originX - 50, ground + 25);
    if (trail.length > 1) { ctx.strokeStyle = '#45dfc255'; ctx.lineWidth = 2; ctx.beginPath(); trail.forEach((p, i) => { const q = screen(p); i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y); }); ctx.stroke(); }
    if (impact) { const age = (performance.now() - impact.time) / 1000; if (age < 1) { const ip = screen({ x: impact.x, y: 0 }); ctx.save(); ctx.globalAlpha = 1 - age; ctx.strokeStyle = impact.safe ? '#5dffce' : '#ff976b'; ctx.lineWidth = 3; ctx.beginPath(); ctx.ellipse(ip.x, ground, 15 + age * 110, 4 + age * 18, 0, Math.PI, 2 * Math.PI); ctx.stroke(); ctx.restore(); } }
    const pos = screen(s);
    ctx.save(); ctx.translate(pos.x, pos.y); ctx.rotate(-s.a); ctx.scale(scale, scale);
    ctx.fillStyle = '#d7e1e5'; ctx.strokeStyle = '#f3fbff'; ctx.lineWidth = .035; ctx.beginPath();
    ctx.moveTo(-2.2, -.35); ctx.lineTo(-1.8, -.5); ctx.lineTo(-1, -.8); ctx.lineTo(.9, -.8); ctx.lineTo(1.5, -.45); ctx.lineTo(2.2, -.3); ctx.lineTo(2.2, .4); ctx.lineTo(-2.2, .4); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = '#284959'; ctx.beginPath(); ctx.moveTo(-.9, -.72); ctx.lineTo(.8, -.72); ctx.lineTo(1.25, -.42); ctx.lineTo(-1.4, -.42); ctx.closePath(); ctx.fill();
    for (const x of [-1.45, 1.45]) { ctx.fillStyle = '#07141d'; ctx.beginPath(); ctx.arc(x, .43, .29, 0, Math.PI * 2); ctx.fill(); ctx.fillStyle = '#8298a2'; ctx.beginPath(); ctx.arc(x, .43, .13, 0, Math.PI * 2); ctx.fill(); }
    ctx.fillStyle = '#f46054'; ctx.fillRect(-2.22, -.1, .1, .16); ctx.fillStyle = '#fff7cf'; ctx.fillRect(2.12, -.1, .1, .16);
    jets.forEach(([x, y, dx, dy], i) => drawThruster(x, y, dx, dy, i));
    ctx.fillStyle = '#068f87'; ctx.beginPath(); ctx.arc(0, 0, .08, 0, Math.PI * 2); ctx.fill(); ctx.restore();
    if (!run) {
      const hp = screen(point(0, 1.8)); line(pos.x, pos.y, hp.x, hp.y, '#74d9ce88', 1.5);
      ctx.fillStyle = '#123b45'; ctx.strokeStyle = '#72e4d4'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(hp.x, hp.y, 13, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#b1fff1'; ctx.font = 'bold 17px system-ui'; ctx.fillText('↻', hp.x - 7, hp.y + 6); ctx.font = '11px system-ui'; ctx.fillText('Kéo để xoay', hp.x + 18, hp.y + 4);
    }
    if ($('forces').checked) {
      ctx.font = 'bold 11px system-ui';
      jets.forEach(([x, y], i) => { const p = screen(point(x, y)), label = screen(point(x + (i >= 2 ? (x < 0 ? -.55 : .55) : 0), y + (i < 2 ? -.65 : (y > 0 ? .6 : -.6)))); ctx.fillStyle = active[i] ? '#ffd16c' : '#bacdd5'; ctx.fillText('V' + (i + 1), label.x - 8, label.y); line(p.x, p.y, label.x, label.y - 9, '#55707d'); });
    }
    ctx.fillStyle = '#7795a4'; ctx.font = '12px system-ui'; ctx.fillText('KÉO THÂN: DI CHUYỂN · KÉO ↻: XOAY 360°', 20, 25);
    // đồng hồ 5 s
    const tf = clamp(s.time / C.limit(s), 0, 1), bx = W - 190, by = 16;
    ctx.fillStyle = '#1c3942'; ctx.fillRect(bx, by, 170, 8); ctx.fillStyle = tf > .85 ? '#ff976b' : '#45dfc2'; ctx.fillRect(bx, by, 170 * tf, 8);
    ctx.fillStyle = '#bacdd5'; ctx.fillText('t = ' + s.time.toFixed(2) + ' / ' + C.limit(s) + ' s', bx, by + 24);
    $('mh').textContent = s.y.toFixed(2) + ' m'; $('mv').textContent = s.vy.toFixed(2) + ' m/s';
    $('ma').textContent = (wrap(s.a) * 180 / Math.PI).toFixed(1) + '°'; $('mq').textContent = s.q.toFixed(0) + '%';
    $('mt').textContent = s.time.toFixed(2) + ' s';
    $('mf').textContent = s.flipReq ? (s.flipDone ? '✓ xong' : Math.round(100 * C.flipProgress(s)) + '%') : 'không cần';
  }

  // ------------------------------------------------------------- điều khiển
  function start() { if (evaluating) return; if (ended) reset(); if (s.time === 0) { s = C.makeState(s.x, s.y, s.a); sub = 0; epReturn = 0; trail = []; } run = true; acc = 0; $('status').textContent = 'Đang mô phỏng' + ($('mode').value === 'dqn' ? ' · DQN' : ''); $('pause').textContent = 'Tạm dừng'; sync(); }
  $('run').onclick = start;
  $('pause').onclick = () => { if (ended || (s.time === 0 && !run)) return; run = !run; acc = 0; $('pause').textContent = run ? 'Tạm dừng' : 'Tiếp tục'; $('status').textContent = run ? 'Đang mô phỏng' : 'Tạm dừng'; sync(); };
  $('reset').onclick = reset;
  ['angle', 'height'].forEach(id => $(id).oninput = () => { reset(); });
  $('mode').onchange = () => { manual.fill(false); active.fill(false); sync(); };
  $('off').onclick = () => { manual.fill(false); active.fill(false); $('mode').value = 'manual'; sync(); };
  $('lift').onclick = () => { if (ended) return; $('mode').value = 'manual'; manual = jets.map((_, i) => i < 2); active = [...manual]; sync(); };
  function pointerWorld(e) { const r = c.getBoundingClientRect(); return { x: (e.clientX - r.left - originX) / scale, y: (ground - e.clientY + r.top) / scale }; }
  c.onpointerdown = e => {
    if (evaluating) return;
    const p = pointerWorld(e), dx = p.x - s.x, dy = p.y - s.y, lx = Math.cos(s.a) * dx + Math.sin(s.a) * dy, ly = -Math.sin(s.a) * dx + Math.cos(s.a) * dy;
    const hp = screen(point(0, 1.8)), r = c.getBoundingClientRect(), hitHandle = !run && Math.hypot(e.clientX - r.left - hp.x, e.clientY - r.top - hp.y) < 22;
    if (hitHandle || (Math.abs(lx) < 2.6 && Math.abs(ly) < 1.1)) {
      drag = true; dragMode = hitHandle || e.shiftKey ? 'rotate' : 'move'; rotationOffset = s.a - Math.atan2(dy, dx);
      run = false; ended = false; acc = 0; dragOffset = { x: dx, y: dy }; c.classList.add('dragging'); c.setPointerCapture(e.pointerId);
      $('status').textContent = dragMode === 'rotate' ? 'Đang xoay · cho phép dựng đứng / lật ngược' : 'Đang kéo · thả chuột để đặt xe';
    }
  };
  c.onpointermove = e => {
    if (!drag) return;
    const p = pointerWorld(e); let a = wrap(s.a), x = s.x, y = s.y;
    if (dragMode === 'rotate') { a = wrap(Math.atan2(p.y - s.y, p.x - s.x) + rotationOffset); $('angle').value = Math.round(a * 180 / Math.PI); }
    else { startX = clamp(p.x - dragOffset.x, -20, 20); x = startX; y = clamp(p.y - dragOffset.y, 1.5, 24); }
    s = C.makeState(x, y, a); $('height').value = s.y.toFixed(1);
    sub = 0; impact = null; trail = []; epReturn = 0; active.fill(false); manual.fill(false); sync();
  };
  function endDrag() { if (!drag) return; drag = false; c.classList.remove('dragging'); reset(); $('status').textContent = 'Đã đặt xe · nhấn Thả xe'; }
  c.onpointerup = endDrag; c.onpointercancel = endDrag; c.onlostpointercapture = endDrag;
  document.addEventListener('visibilitychange', () => { if (document.hidden && run) { run = false; acc = 0; $('pause').textContent = 'Tiếp tục'; $('status').textContent = 'Tạm dừng khi ẩn tab'; } });

  // ------------------------------------------------------- mô hình & bảng tham số
  for (const [host, id, box, label] of [['networkHost', 'network', '0 0 900 360', 'Mạng neural DQN và kích hoạt các nút'], ['chartHost', 'learningChart', '0 0 440 250', 'Lịch sử huấn luyện offline']]) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'); svg.id = id; svg.setAttribute('viewBox', box); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', label); $(host).append(svg);
  }
  function loadModel(m, source) {
    const p = new QPolicy(m); // kiểm tra kích thước
    if (m.env && ((m.env.HALF_WIDTH ?? C.HALF_WIDTH) !== C.HALF_WIDTH || (m.env.CEILING ?? C.CEILING) !== C.CEILING || m.env.T_MAX !== C.T_MAX || m.env.H_FLIP !== C.H_FLIP || (m.env.T_MAX_FLIP ?? C.T_MAX_FLIP) !== C.T_MAX_FLIP)) throw Error('Mô hình train với biên/trần/T_MAX/H_FLIP khác lõi JS hiện tại.');
    model = m; net = p;
    Object.assign(C.REWARD, m.reward || {}); Object.assign(C.SHAPING, m.shaping || {});
    lastPass = net.forward(C.obs(s)); lastAction = argmax(lastPass.q);
    renderModel(source); renderLive();
  }
  function kv(rows) { return rows.map(([k, v]) => `<div><small>${k}</small><strong>${v}</strong></div>`).join(''); }
  function renderModel(source) {
    const T = model.train || {}, st = T.starts || {}, te = model.test, va = model.validation;
    $('modelSource').textContent = source + ' · ' + (model.origin || '') + (model.created ? ' · ' + model.created : '');
    $('netTitle').textContent = 'Double DQN · ' + model.sizes.join(' → ') + ' · ReLU · trọng số train offline';
    $('trainParams').innerHTML = kv([
      ['Kiến trúc', model.sizes.join('-')], ['Thuật toán', T.algorithm || 'Double DQN'], ['Loss / tối ưu', (T.loss || 'Huber') + ' / ' + (T.optimizer || 'Adam')],
      ['Learning rate', fmt(T.lr, 6) + ' → ' + fmt(T.lr_end, 6)], ['Gamma γ', fmt(T.gamma, 3)], ['n-step', T.n_step],
      ['Batch', T.batch], ['Replay buffer', fmt(T.buffer, 0)], ['Target sao chép', 'mỗi ' + fmt(T.target_every, 0) + ' cập nhật'],
      ['Cập nhật / bước vector', T.updates_per_step], ['Env song song', T.n_envs], ['ε khám phá', fmt(T.eps_start) + ' → ' + fmt(T.eps_end) + ' (' + Math.round((T.eps_frac || 0) * 100) + '% bước)'],
      ['Seed', T.seed], ['Bước môi trường', fmt(T.steps_done, 0)], ['Lượt (episode)', fmt(T.episodes, 0)], ['Cập nhật gradient', fmt(T.updates, 0)],
      ['Checkpoint chọn', 'bước ' + fmt(T.best_step, 0)], ['Thời gian train', fmt(T.minutes, 1) + ' phút'],
      ['Miền thả', 'x ±' + st.x_range + ' m · cao ' + st.y_min + '–' + st.y_max + ' m · góc ±' + st.angle_deg + '°'], ['Tỷ lệ ca cao (lộn vòng)', Math.round((st.p_high || 0) * 100) + '%'],
    ]);
    const R = model.reward || C.REWARD, S = model.shaping || C.SHAPING;
    $('rewardTable').innerHTML = [
      ['Đáp an toàn', '+' + R.land], ['Hai bánh trong vùng xanh |x| ≤ ' + C.ZONE + ' m', '+' + R.zone], ['Đáp ngoài vùng xanh', '−' + (R.outside ?? 5) + ' × số mét vượt khỏi vùng'],
      ['Lộn vòng xong (khi bắt buộc)', '+' + R.flip], ['Đáp nhưng bỏ lộn vòng', '−' + R.noflip],
      ['Đáp nhanh', '+' + R.fast + ' × (T − t)/T, T = 5 s hoặc 7 s'], ['Va chạm', '−' + R.crash + ' − ' + R.impact + '(vx²+vy²) − ' + R.tilt + '(1−cosθ) − ' + (R.spin ?? 0) + '|ω|'],
      ['Hết ' + C.T_MAX + ' s (ca lộn: ' + C.T_MAX_FLIP + ' s) chưa đáp', '−' + R.timeout], ['Quá cao / ra khỏi biên', '−' + R.bound], ['Mỗi giây bay', '−' + R.time], ['Mỗi % khí', '−' + R.fuel],
      ['Shaping Φ(s)', '−' + S.dist + '·khoảng cách − ' + S.speed + '·|v| − [không lộn] (' + S.spin + '|ω| + ' + S.upright + '(1−cosθ)) + [bắt buộc] ' + S.flip + '·tiến độ lộn'],
      ['Reward học', (model.reward_scale ?? .01) + ' × (r + γΦ(s′) − Φ(s)), Φ(kết thúc) = 0'],
    ].map(([k, v]) => `<tr><td>${k}</td><td><b>${v}</b></td></tr>`).join('');
    const line = (r, name) => r ? `${name}: <b>${r.success}/${r.n}</b> đạt yêu cầu · vùng xanh ${r.zone ?? 0}/${r.safe} · lộn vòng ${r.flip_success}/${r.flip_cases} · đáp thường ${r.flat_success}/${r.flat_cases} · va chạm ${r.crash} · hết giờ ${r.timeout} · vượt biên ${r.outside} · thời gian đáp TB ${fmt(r.avg_land_time)} s (max ${fmt(r.max_land_time)} s)` : '';
    $('pyResult').innerHTML = [line(va, 'Validation Python (seed 10000, chọn checkpoint)'), line(te, 'Test Python (seed 20000, ε = 0)')].filter(Boolean).join('<br>');
    $('learningChart').innerHTML = plotSVG(model.history || []);
  }
  function plotSVG(h) {
    if (!h.length) return '<text x="10" y="20" font-size="11" fill="#506774">Không có lịch sử huấn luyện trong file.</text>';
    const lanes = [['train_return', 'Reward TB lượt train', '#0b9a89'], ['val_success', 'Validation thành công /100', '#3d6fd1'], ['train_flip', 'Train: tỷ lệ đạt ca lộn vòng', '#c9a227'], ['loss', 'Loss Huber', '#df9850']];
    let out = '<rect width="440" height="250" fill="#f2f6f7"/>';
    lanes.forEach(([k, label, col], li) => {
      const arr = h.map(r => r[k]), y = li * 62, lo = Math.min(...arr), hi = Math.max(...arr), span = hi - lo || 1;
      const pts = arr.map((v, i) => (8 + i * 424 / Math.max(1, arr.length - 1)).toFixed(1) + ',' + (y + 56 - (v - lo) / span * 38).toFixed(1)).join(' ');
      out += `<text x="8" y="${y + 13}" font-size="10" fill="#506774">${label} · ${fmt(lo, 2)} … ${fmt(hi, 2)}</text><polyline points="${pts}" fill="none" stroke="${col}" stroke-width="2"/>`;
    });
    out += `<text x="432" y="246" text-anchor="end" font-size="9" fill="#7a8b96">${fmt(h.at(-1).step, 0)} bước</text>`;
    return out;
  }
  function renderLive() {
    if (!net) return;
    if (!lastPass) lastPass = net.forward(C.obs(s));
    const q = lastPass.q, order = q.map((v, i) => i).sort((a, b) => q[b] - q[a]);
    $('learnMetrics').innerHTML = kv([
      ['Thời gian bay', s.time.toFixed(2) + ' / ' + C.limit(s) + ' s'], ['Lộn vòng', s.flipReq ? (s.flipDone ? 'đã xong' : Math.round(100 * C.flipProgress(s)) + '%') : 'không bắt buộc'],
      ['Reward lượt hiện tại', fmt(epReturn, 1)], ['Q lớn nhất', fmt(q[order[0]], 3)],
    ]);
    $('network').innerHTML = networkSVG();
    $('qValues').innerHTML = '<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">' + jets.map((_, i) => '<div style="padding:14px;border-radius:9px;text-align:center;background:' + ((lastAction & (1 << i)) ? '#d8f5e9' : '#edf1f4') + '"><b>V' + (i + 1) + '</b><br>' + ((lastAction & (1 << i)) ? '● MỞ' : '○ ĐÓNG') + '</div>').join('') + '</div>'
      + '<p>Tổ hợp [V1 … V4]: <b>' + valveCode(lastAction) + '</b> · Q = <b>' + q[lastAction].toFixed(4) + '</b> · chọn argmax trong 16 tổ hợp (ε = 0)</p>'
      + order.slice(0, 6).map(i => { const lo = q[order[15]], hi = q[order[0]]; return `<div class="qrow${i === lastAction ? ' chosen' : ''}"><span>[${valveCode(i)}]</span><meter min="0" max="1" value="${((q[i] - lo) / (hi - lo || 1)).toFixed(3)}"></meter><span>${q[i].toFixed(3)}</span></div>`; }).join('');
    if (lastBreak) {
      const b = lastBreak;
      $('rewardBreakdown').textContent = 'Bước 0,1 s gần nhất: đáp ' + fmt(b.land) + ' + vùng ' + fmt(b.zone) + ' + ngoài vùng ' + fmt(b.outside) + ' + lộn vòng ' + fmt(b.flip) + ' + nhanh ' + fmt(b.fast) + ' + va chạm ' + fmt(b.crash + b.impact + b.tilt) + ' + biên/hết giờ ' + fmt(b.bound) + ' + thời gian ' + fmt(b.time, 3) + ' + khí ' + fmt(b.fuel, 3) + ' = ' + fmt(b.total, 3) + ' · shaping F = ' + fmt(b.shaping, 3) + ' · reward học = ' + fmt((model.reward_scale ?? .01) * (b.total + b.shaping), 4);
    }
  }
  function networkSVG() {
    const acts = lastPass.acts, sizes = net.sizes, n = sizes.length;
    const pts = sizes.map((size, l) => Array.from({ length: Math.min(12, size) }, (_, j) => ({ x: 60 + l * 780 / (n - 1), y: 62 + j * 245 / Math.max(1, Math.min(12, size) - 1) })));
    let out = '';
    for (let l = 1; l < n; l++) pts[l].forEach((p, j) => pts[l - 1].forEach((q, i) => { const w = net.layers[l - 1].w[j][i]; out += `<line x1="${q.x}" y1="${q.y}" x2="${p.x}" y2="${p.y}" stroke="${w >= 0 ? '#41bcae' : '#e79b57'}" stroke-opacity="${clamp(Math.abs(w) * .5, .04, .5)}" stroke-width="1"/>`; }));
    const inNames = ['x', 'h', 'vx', 'vy', 'sinθ', 'cosθ', 'ω', 'lộn còn', 't/T'];
    pts.forEach((P, l) => {
      out += `<text x="${P[0].x}" y="22" text-anchor="middle" fill="#bacdd5" font-size="13">${l === 0 ? 'Trạng thái' : l === n - 1 ? 'Q(s,a)' : 'Ẩn ' + l} · ${sizes[l]}${sizes[l] > 12 ? ' (vẽ 12)' : ''}</text>`;
      P.forEach((p, j) => {
        const v = acts[l]?.[j] || 0, chosen = l === n - 1 && j === lastAction;
        out += `<g data-layer="${l}" data-node="${j}" tabindex="0" role="button" aria-label="Lớp ${l} nút ${j}" style="cursor:pointer"><circle cx="${p.x}" cy="${p.y}" r="9" fill="${v >= 0 ? '#138c83' : '#a36b39'}" stroke="${chosen ? '#fff' : '#87acae'}" stroke-width="${chosen ? 3 : 1}"/><title>Nút ${j} = ${v.toFixed(4)}</title></g>`;
        if (l === 0) out += `<text x="${p.x - 16}" y="${p.y + 4}" text-anchor="end" fill="#88a6b3" font-size="11">${inNames[j]}</text>`;
      });
    });
    return out;
  }
  $('networkHost').addEventListener('click', e => {
    const g = e.target.closest('[data-layer]'); if (!g || !net) return;
    const l = +g.dataset.layer, j = +g.dataset.node, v = lastPass?.acts[l]?.[j] ?? 0, L = net.layers[l - 1];
    $('neuronInfo').textContent = 'Lớp ' + l + ' · nút ' + j + ' · activation ' + v.toFixed(5) + (L ? ' · bias ' + L.b[j].toFixed(5) + ' · ' + L.w[j].length + ' trọng số vào: ' + L.w[j].slice(0, 8).map(v => v.toFixed(3)).join(', ') + (L.w[j].length > 8 ? '…' : '') : ' · đầu vào đã chuẩn hóa');
  });

  // ---------------------------------------------------------- kiểm tra 100 lượt
  $('evaluateNet').onclick = async () => {
    if (!net || evaluating) return;
    evaluating = true; run = false; $('evaluateNet').disabled = true;
    const st = model.train?.starts || {}, gamma = model.train?.gamma ?? .99;
    const r = { success: 0, flip_cases: 0, flip_success: 0, flat_cases: 0, flat_success: 0, crash: 0, timeout: 0, outside: 0, times: [], ret: 0 };
    try {
      const starts = C.testStarts(100, 20000, st);
      for (let i = 0; i < starts.length; i++) {
        const z = C.makeState(...starts[i]); let tr, ret = 0;
        do { tr = C.decisionStep(z, net.act(C.obs(z)), gamma); ret += tr.r; } while (!tr.done);
        r.ret += ret;
        if (z.flipReq) { r.flip_cases++; r.flip_success += tr.success; } else { r.flat_cases++; r.flat_success += tr.success; }
        r.success += tr.success; if (tr.safe) r.times.push(z.time);
        if (!tr.safe) tr.end.collision ? r.crash++ : tr.end.exit === 'timeout' ? r.timeout++ : r.outside++;
        if (i % 10 === 9) { $('evalResult').textContent = 'Đang kiểm tra ' + (i + 1) + '/100…'; await new Promise(res => setTimeout(res, 0)); }
      }
      const avg = r.times.length ? r.times.reduce((a, b) => a + b, 0) / r.times.length : null;
      $('evalResult').innerHTML = `Kiểm tra bằng lõi JS (seed 20000, ε = 0): <b>${r.success}/100</b> đạt yêu cầu · lộn vòng ${r.flip_success}/${r.flip_cases} · đáp thường ${r.flat_success}/${r.flat_cases} · va chạm ${r.crash} · hết giờ ${r.timeout} · vượt biên ${r.outside} · thời gian đáp TB ${fmt(avg)} s (max ${fmt(r.times.length ? Math.max(...r.times) : null)} s) · reward TB ${fmt(r.ret / 100, 1)}.` + (model.test ? (model.test.success === r.success ? ' <b>Khớp</b> kết quả Python.' : ' Lệch Python (' + model.test.success + '/100): kiểm tra lại roadster_core.js và roadster_env.py.') : '');
    } catch (e) { $('evalResult').textContent = 'Lỗi kiểm tra: ' + e.message; }
    finally { evaluating = false; $('evaluateNet').disabled = false; }
  };
  $('testNet').onclick = () => { $('mode').value = 'dqn'; reset(); start(); };
  $('randomStart').onclick = () => {
    const st = model?.train?.starts || { x_range: 5, y_min: 2.5, y_max: 23, angle_deg: 30 };
    const x = (Math.random() * 2 - 1) * st.x_range, y = st.y_min + Math.random() * (st.y_max - st.y_min), a = Math.round((Math.random() * 2 - 1) * st.angle_deg);
    startX = x; $('height').value = y.toFixed(1); $('angle').value = a; $('mode').value = 'dqn'; reset(); start();
  };
  $('weightsFile').onchange = async e => {
    const f = e.target.files[0]; if (!f) return;
    try { let txt = await f.text(); txt = txt.replace(/^[\s\S]*?window\.ROADSTER_MODEL\s*=\s*/, '').replace(/;\s*$/, ''); loadModel(JSON.parse(txt), 'File ' + f.name); $('evalResult').textContent = 'Đã nạp ' + f.name + '. Bấm Kiểm tra 100 lượt để xác nhận trên lõi JS.'; }
    catch (err) { $('evalResult').textContent = 'Không nạp được: ' + err.message; }
    e.target.value = '';
  };

  // --------------------------------------------------------------- khởi động
  reset();
  if (window.ROADSTER_MODEL) { try { loadModel(window.ROADSTER_MODEL, 'roadster_weights.js'); } catch (e) { $('modelSource').textContent = 'Lỗi nạp roadster_weights.js: ' + e.message; } }
  else $('modelSource').textContent = 'Chưa có js/roadster_weights.js — chạy python/train_dqn.py hoặc nạp file JSON.';
  function frame(ms) {
    const dt = Math.min(.05, (ms - last) / 1000 || 0); last = ms;
    if (run) { acc += dt; while (acc >= C.DT && run) { step(); acc -= C.DT; } }
    draw();
    if (ms - displayAt > 150) { displayAt = ms; if (net) { if (!run) { lastPass = net.forward(C.obs(s)); lastAction = $('mode').value === 'dqn' ? argmax(lastPass.q) : lastAction; } renderLive(); } }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  window.RoadsterUI = { get: () => ({ s, model, net, run, ended }), reset, start };
})();
