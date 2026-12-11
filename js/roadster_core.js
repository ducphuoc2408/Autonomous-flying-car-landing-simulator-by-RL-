/* Roadster 4 vòi — lõi mô phỏng dùng chung (không DOM).
 * Bản sao 1-1 của python/roadster_env.py: hằng số, tích phân, tiếp xúc, quan sát, phần thưởng.
 * Chạy được trong trình duyệt (window.RoadsterCore) và Node (module.exports) để kiểm tra khớp. */
(function (root) {
  'use strict';
  const MASS = 1200, INERTIA = MASS * (4.4 ** 2 + 0.9 ** 2) / 12, G = 9.81;
  const DT = 1 / 120, SUBSTEPS = 12, T_MAX = 5.0, T_MAX_FLIP = 7.0, HALF_WIDTH = 24, CEILING = 28;
  const H_FLIP = 17.0, FLIP_DONE = 2 * Math.PI - 0.35, ZONE = 3.0;
  const JETS = [[-1.5, -.45, 0, 1], [1.5, -.45, 0, 1], [-2.2, 0, 1, 0], [2.2, 0, -1, 0]];
  const JET_FORCE = [9000, 9000, 6000, 6000], JET_FUEL = [3, 3, 2, 2];
  const BODY = [[-2.2, .35], [-1.8, .5], [-1, .8], [.9, .8], [1.5, .45], [2.2, .3], [2.2, -.4], [-2.2, -.4]];
  const WHEELS = [-1.45, 1.45];
  const N_ACTIONS = 16, OBS_DIM = 9;
  // Mặc định; khi nạp mô hình, UI dùng model.reward / model.shaping đi kèm để hiển thị.
  const REWARD = { land: 100, zone: 100, outside: 5, flip: 100, noflip: 60, fast: 40, crash: 30, impact: 2, tilt: 10, spin: 5, timeout: 150, bound: 150, time: 2, fuel: 0.1 };
  const SHAPING = { dist: 5, speed: 3, spin: 5, upright: 20, flip: 60 };
  const REWARD_SCALE = 0.01;

  const clamp = (x, l, h) => Math.max(l, Math.min(h, x));
  const wrap = a => Math.atan2(Math.sin(a), Math.cos(a));
  const actionValves = a => [0, 1, 2, 3].map(i => ((a >> i) & 1) === 1);

  /** Trạng thái mới. Nâng xe nếu điểm thấp nhất < 0,05 m; đặt cờ bắt buộc lộn vòng. */
  function makeState(x, y, a) {
    const z = { x, y, vx: 0, vy: 0, a, w: 0, q: 100, time: 0, flipReq: false, flipDone: false };
    const low = Math.min(...contacts(z).map(p => p.y));
    if (low < .05) z.y += .05 - low;
    z.flipReq = z.y >= H_FLIP;
    return z;
  }

  /** 2 điểm đáy bánh + 8 điểm thân, tọa độ thế giới. */
  function contacts(z) {
    const c = Math.cos(z.a), s = Math.sin(z.a), out = [];
    for (const wx of WHEELS) out.push({ x: z.x + c * wx - s * (-.43), y: z.y + s * wx + c * (-.43) - .29 });
    for (const [bx, by] of BODY) out.push({ x: z.x + c * bx - s * by, y: z.y + s * bx + c * by });
    return out;
  }

  /** Một bước vật lý 1/120 s. on = [bool×4]. */
  function integrate(z, on, dt = DT) {
    const c = Math.cos(z.a), s = Math.sin(z.a);
    let fx = 0, fy = -MASS * G, tau = 0;
    for (let i = 0; i < 4; i++) {
      if (!on[i] || !(z.q > 0)) continue;
      const [jx, jy, dx, dy] = JETS[i], f = JET_FORCE[i];
      fx = fx + f * (c * dx - s * dy);
      fy = fy + f * (s * dx + c * dy);
      tau = tau + f * (jx * dy - jy * dx);
      z.q = Math.max(0, z.q - dt * JET_FUEL[i]);
    }
    z.vx = z.vx + fx / MASS * dt; z.vy = z.vy + fy / MASS * dt; z.w = z.w + tau / INERTIA * dt;
    z.x = z.x + z.vx * dt; z.y = z.y + z.vy * dt; z.a = z.a + z.w * dt;
    z.time = z.time + dt;
    if (z.flipReq && Math.abs(z.a) >= FLIP_DONE) z.flipDone = true;
  }

  /** Phần lộn vòng còn thiếu, 0…1 (0 nếu không bắt buộc hoặc đã xong). */
  function flipRemain(z) {
    return z.flipReq && !z.flipDone ? clamp(1 - Math.abs(z.a) / (2 * Math.PI), 0, 1) : 0;
  }
  function flipProgress(z) {
    return z.flipDone ? 1 : Math.min(1, Math.abs(z.a) / (2 * Math.PI));
  }

  /** Giới hạn thời gian: 7 s nếu bắt buộc lộn vòng, ngược lại 5 s. */
  const limit = z => z.flipReq ? T_MAX_FLIP : T_MAX;

  /** Quan sát 9 chiều cho mạng. */
  function obs(z) {
    return [z.x / 10, z.y / 15, z.vx / 10, z.vy / 10, Math.sin(z.a), Math.cos(z.a), z.w / 5, flipRemain(z), z.time / limit(z)]
      .map(v => clamp(v, -5, 5));
  }

  /** Kiểm tra sau mỗi bước vật lý. Trả về null khi còn bay. */
  function checkEnd(z) {
    const ps = contacts(z), low = Math.min(...ps.map(p => p.y));
    if (low <= 0) {
      const ang = wrap(z.a);
      const safe = Math.abs(z.vy) < 1 && Math.abs(z.vx) < .5 && Math.abs(ang) < 5 * Math.PI / 180 && Math.abs(z.w) < .2 && ps.slice(2).every(p => p.y > 0);
      return { collision: true, safe, low, impact: { vx: z.vx, vy: z.vy, a: z.a, w: z.w } };
    }
    const exit = z.y > CEILING ? 'too_high' : Math.abs(z.x) > HALF_WIDTH ? 'outside' : z.time >= limit(z) - 1e-9 ? 'timeout' : '';
    return exit ? { collision: false, safe: false, exit } : null;
  }

  function potential(z) {
    const dist = Math.hypot(z.x, Math.max(0, z.y - .72)), speed = Math.hypot(z.vx, z.vy);
    const flipping = z.flipReq && !z.flipDone;
    let phi = -SHAPING.dist * dist - SHAPING.speed * speed;
    phi += flipping ? 0 : -SHAPING.spin * Math.abs(z.w) - SHAPING.upright * (1 - Math.cos(z.a));
    if (z.flipReq) phi += SHAPING.flip * flipProgress(z);
    return phi;
  }

  /** Phần thưởng gốc của một bước quyết định, tách thành phần. */
  function rewardOf(z, end, q0, t0) {
    const R = REWARD, b = { land: 0, zone: 0, outside: 0, flip: 0, fast: 0, crash: 0, impact: 0, tilt: 0, bound: 0 };
    b.time = -R.time * (z.time - t0); b.fuel = -R.fuel * (q0 - z.q);
    if (end && end.collision) {
      const im = end.impact;
      b.impact = -R.impact * (im.vx * im.vx + im.vy * im.vy);
      b.tilt = -R.tilt * (1 - Math.cos(im.a)) - R.spin * Math.abs(im.w);
      if (end.safe) {
        const wh = contacts(z).slice(0, 2);
        b.land = R.land;
        const inZone = Math.abs(wh[0].x) <= ZONE && Math.abs(wh[1].x) <= ZONE;
        b.zone = inZone ? R.zone : 0;
        b.outside = inZone ? 0 : -R.outside * Math.max(0, Math.max(Math.abs(wh[0].x), Math.abs(wh[1].x)) - ZONE);
        b.flip = z.flipReq ? (z.flipDone ? R.flip : -R.noflip) : 0;
        b.fast = R.fast * Math.max(0, limit(z) - z.time) / limit(z);
      } else b.crash = -R.crash;
    } else if (end) b.bound = end.exit === 'timeout' ? -R.timeout : -R.bound;
    b.total = b.land + b.zone + b.outside + b.flip + b.fast + b.crash + b.impact + b.tilt + b.bound + b.time + b.fuel;
    return b;
  }

  /** Một quyết định = 12 bước vật lý với tổ hợp van cố định. Thay đổi z tại chỗ. */
  function decisionStep(z, action, gamma = 0.99) {
    const on = actionValves(action), phi0 = potential(z), q0 = z.q, t0 = z.time;
    let end = null;
    for (let k = 0; k < SUBSTEPS && !end; k++) {
      integrate(z, on);
      end = checkEnd(z);
      if (end && end.collision) z.y -= end.low;
    }
    const breakdown = rewardOf(z, end, q0, t0);
    const shaping = gamma * (end ? 0 : potential(z)) - phi0;
    const success = !!(end && end.safe && (!z.flipReq || z.flipDone));
    return { done: !!end, end, safe: !!(end && end.safe), success, r: breakdown.total, shaping, breakdown, on };
  }

  /** Bộ test cố định, cùng LCG với python/roadster_env.py lcg_starts. */
  function testStarts(count = 100, seed = 20000, o = {}) {
    const xr = o.x_range ?? 5, y0 = o.y_min ?? 2.5, y1 = o.y_max ?? 23, ang = o.angle_deg ?? 30;
    let v = seed >>> 0;
    const rnd = () => { v = (Math.imul(v, 1664525) + 1013904223) >>> 0; return v / 4294967296; };
    const out = [];
    for (let i = 0; i < count; i++) {
      const x = rnd() * 2 * xr - xr, y = y0 + rnd() * (y1 - y0), a = (rnd() * 2 - 1) * ang * Math.PI / 180;
      out.push([x, y, a]);
    }
    return out;
  }

  const api = {
    MASS, INERTIA, G, DT, SUBSTEPS, T_MAX, T_MAX_FLIP, limit, HALF_WIDTH, CEILING, H_FLIP, FLIP_DONE, ZONE, JETS, JET_FORCE, JET_FUEL,
    BODY, WHEELS, N_ACTIONS, OBS_DIM, REWARD, SHAPING, REWARD_SCALE,
    clamp, wrap, actionValves, makeState, contacts, integrate, flipRemain, flipProgress, obs, checkEnd, potential,
    rewardOf, decisionStep, testStarts,
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.RoadsterCore = api;
})(typeof window !== 'undefined' ? window : globalThis);
