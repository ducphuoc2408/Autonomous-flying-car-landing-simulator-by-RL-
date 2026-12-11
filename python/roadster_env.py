"""
Roadster 4 vòi — môi trường mô phỏng vector hóa (NumPy).

File này là bản sao 1-1 của js/roadster_core.js. Mọi hằng số, thứ tự phép
tính tích phân, điểm tiếp xúc, quan sát và phần thưởng phải giữ giống hệt
để mạng train ở Python chạy đúng trong trình duyệt.
Kiểm tra khớp: `node tools/parity_check.js` (so 100 quỹ đạo).
"""
import math
import numpy as np

# ----------------------------------------------------------------- vật lý
MASS = 1200.0
INERTIA = MASS * (4.4 ** 2 + 0.9 ** 2) / 12
G = 9.81
DT = 1 / 120
SUBSTEPS = 12                     # 1 quyết định = 12 bước vật lý = 0,1 s
T_MAX = 5.0                       # ca thường: phải đáp trong 5 s
T_MAX_FLIP = 7.0                  # ca bắt buộc lộn vòng: lộn + đáp trong 7 s
HALF_WIDTH = 24.0                 # biên ngang: |x| > 24 m là ra khỏi khu vực
CEILING = 28.0                    # trần: trọng tâm > 28 m là bay quá cao
H_FLIP = 17.0                     # thả từ trọng tâm >= 17 m thì bắt buộc lộn vòng
FLIP_DONE = 2 * math.pi - 0.35    # |góc tích lũy| >= ~340° coi là đã lộn 1 vòng
ZONE = 3.0

# (x, y, dx, dy) trong hệ thân xe
JETS = [(-1.5, -0.45, 0.0, 1.0), (1.5, -0.45, 0.0, 1.0),
        (-2.2, 0.0, 1.0, 0.0), (2.2, 0.0, -1.0, 0.0)]
JET_FORCE = [9000.0, 9000.0, 6000.0, 6000.0]
JET_FUEL = [3.0, 3.0, 2.0, 2.0]   # % khí / giây
BODY = [(-2.2, .35), (-1.8, .5), (-1, .8), (.9, .8), (1.5, .45), (2.2, .3), (2.2, -.4), (-2.2, -.4)]
WHEELS = [-1.45, 1.45]

N_ACTIONS = 16                    # bit i = van V(i+1)
OBS_DIM = 9

# -------------------------------------------------------------- phần thưởng
REWARD = dict(
    land=100.0,        # đáp an toàn
    zone=100.0,        # cả hai bánh trong vùng xanh |x| <= 3
    outside=5.0,       # mỗi mét đáp ngoài vùng xanh
    flip=100.0,        # đã lộn vòng khi bắt buộc
    noflip=60.0,       # đáp an toàn nhưng bỏ lộn vòng khi bắt buộc
    fast=40.0,         # thưởng nhanh: fast * (T_lim - t)/T_lim
    crash=30.0,        # va chạm (cộng thêm phạt tốc độ/góc/quay bên dưới)
    impact=2.0,        # * (vx² + vy²) tại va chạm
    tilt=10.0,         # * (1 - cos θ) tại va chạm
    spin=5.0,          # * |ω| tại va chạm
    timeout=150.0,     # hết 5 s chưa đáp
    bound=150.0,       # bay quá cao / ra khỏi biên ngang
    time=2.0,          # mỗi giây bay
    fuel=0.1,          # mỗi % khí
)
SHAPING = dict(dist=5.0, speed=3.0, spin=5.0, upright=20.0, flip=60.0)
REWARD_SCALE = 0.01


def potential(x, y, vx, vy, a, w, flip_req, flip_done):
    """Φ(s). Chỉ dùng cho shaping F = γΦ(s') − Φ(s), Φ(kết thúc) = 0."""
    dist = np.hypot(x, np.maximum(0.0, y - 0.72))
    speed = np.hypot(vx, vy)
    flipping = flip_req & ~flip_done
    progress = np.where(flip_done, 1.0, np.minimum(1.0, np.abs(a) / (2 * math.pi)))
    phi = -SHAPING['dist'] * dist - SHAPING['speed'] * speed
    phi = phi + np.where(flipping, 0.0, -SHAPING['spin'] * np.abs(w) - SHAPING['upright'] * (1 - np.cos(a)))
    phi = phi + np.where(flip_req, SHAPING['flip'] * progress, 0.0)
    return phi


def contacts(x, y, a):
    """Trả về mảng (10, N) độ cao y và (10, N) hoành độ x của các điểm tiếp xúc.
    Thứ tự: 2 bánh rồi 8 điểm thân (giống JS)."""
    c, s = np.cos(a), np.sin(a)
    px, py = [], []
    for wx in WHEELS:
        px.append(x + c * wx - s * (-.43))
        py.append(y + s * wx + c * (-.43) - .29)
    for bx, by in BODY:
        px.append(x + c * bx - s * by)
        py.append(y + s * bx + c * by)
    return np.array(px), np.array(py)


class VecEnv:
    """N môi trường chạy song song. Trạng thái giống object z trong JS."""

    def __init__(self, n, rng):
        self.n = n
        self.rng = rng
        z = np.zeros(n)
        self.x, self.y, self.vx, self.vy, self.a, self.w = z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), z.copy()
        self.q, self.t = z.copy(), z.copy()
        self.flip_req = np.zeros(n, bool)
        self.flip_done = np.zeros(n, bool)

    # ---- khởi tạo
    def set_state(self, idx, x, y, a):
        self.x[idx], self.y[idx], self.a[idx] = x, y, a
        self.vx[idx] = self.vy[idx] = self.w[idx] = 0.0
        self.q[idx], self.t[idx] = 100.0, 0.0
        self.flip_req[idx] = y >= H_FLIP
        self.flip_done[idx] = False
        # nâng xe nếu điểm thấp nhất < 0,05 m (giống constrainInitial)
        _, py = contacts(self.x[idx], self.y[idx], self.a[idx])
        low = py.min(axis=0)
        self.y[idx] += np.where(low < .05, .05 - low, 0.0)
        self.flip_req[idx] = self.y[idx] >= H_FLIP

    def limit(self, idx=slice(None)):
        """Giới hạn thời gian của từng env: 7 s nếu bắt buộc lộn vòng, ngược lại 5 s."""
        return np.where(self.flip_req[idx], T_MAX_FLIP, T_MAX)

    def obs(self, idx=slice(None)):
        flipping = self.flip_req[idx] & ~self.flip_done[idx]
        remain = np.where(flipping, np.clip(1 - np.abs(self.a[idx]) / (2 * math.pi), 0, 1), 0.0)
        o = np.stack([self.x[idx] / 10, self.y[idx] / 15, self.vx[idx] / 10, self.vy[idx] / 10,
                      np.sin(self.a[idx]), np.cos(self.a[idx]), self.w[idx] / 5, remain, self.t[idx] / self.limit(idx)], axis=-1)
        return np.clip(o, -5, 5)

    # ---- một quyết định (0,1 s)
    def step(self, actions):
        n = self.n
        on = [((actions >> i) & 1).astype(bool) for i in range(4)]
        phi0 = potential(self.x, self.y, self.vx, self.vy, self.a, self.w, self.flip_req, self.flip_done)
        q0, t0 = self.q.copy(), self.t.copy()
        alive = np.ones(n, bool)
        collision = np.zeros(n, bool)
        safe = np.zeros(n, bool)
        exit_code = np.zeros(n, np.int8)       # 1 too_high, 2 outside, 3 timeout
        imp_vx, imp_vy, imp_a, imp_w = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        for _ in range(SUBSTEPS):
            m = alive
            if not m.any():
                break
            x, y, vx, vy, a, w, q = (self.x[m], self.y[m], self.vx[m], self.vy[m], self.a[m], self.w[m], self.q[m])
            c, s = np.cos(a), np.sin(a)
            fx = np.zeros_like(x)
            fy = np.full_like(x, -MASS * G)
            tau = np.zeros_like(x)
            for i, (jx, jy, dx, dy) in enumerate(JETS):
                act = on[i][m] & (q > 0)
                f = JET_FORCE[i]
                fx = np.where(act, fx + f * (c * dx - s * dy), fx)
                fy = np.where(act, fy + f * (s * dx + c * dy), fy)
                tau = np.where(act, tau + f * (jx * dy - jy * dx), tau)
                q = np.where(act, np.maximum(0.0, q - DT * JET_FUEL[i]), q)
            vx = vx + fx / MASS * DT
            vy = vy + fy / MASS * DT
            w = w + tau / INERTIA * DT
            x = x + vx * DT
            y = y + vy * DT
            a = a + w * DT
            t = self.t[m] + DT
            self.x[m], self.y[m], self.vx[m], self.vy[m], self.a[m], self.w[m], self.q[m], self.t[m] = x, y, vx, vy, a, w, q, t
            # lộn vòng: chốt khi |góc tích lũy| vượt ngưỡng
            self.flip_done[m] |= self.flip_req[m] & (np.abs(a) >= FLIP_DONE)
            # tiếp xúc
            px, py = contacts(x, y, a)
            low = py.min(axis=0)
            hit = low <= 0
            idx = np.flatnonzero(m)
            if hit.any():
                h = idx[hit]
                ang = np.arctan2(np.sin(a[hit]), np.cos(a[hit]))
                ok = ((np.abs(vy[hit]) < 1) & (np.abs(vx[hit]) < .5) & (np.abs(ang) < 5 * math.pi / 180)
                      & (np.abs(w[hit]) < .2) & (py[2:, hit] > 0).all(axis=0))
                collision[h] = True
                safe[h] = ok
                imp_vx[h], imp_vy[h], imp_a[h], imp_w[h] = vx[hit], vy[hit], a[hit], w[hit]
                self.y[h] -= low[hit]
                alive[h] = False
            rest = ~hit
            if rest.any():
                r = idx[rest]
                xr, yr, tr = x[rest], y[rest], t[rest]
                lim = np.where(self.flip_req[r], T_MAX_FLIP, T_MAX)
                code = np.where(yr > CEILING, 1, np.where(np.abs(xr) > HALF_WIDTH, 2, np.where(tr >= lim - 1e-9, 3, 0)))
                ex = code > 0
                exit_code[r[ex]] = code[ex]
                alive[r[ex]] = False
        done = ~alive

        # ---- phần thưởng gốc
        R = REWARD
        time_cost = R['time'] * (self.t - t0)
        fuel_cost = R['fuel'] * (q0 - self.q)
        in_zone = np.zeros(n, bool)
        outside_dist = np.zeros(n)
        if collision.any():
            px, _ = contacts(self.x, self.y, self.a)
            in_zone = (np.abs(px[0]) <= ZONE) & (np.abs(px[1]) <= ZONE)
            outside_dist = np.maximum(0.0, np.maximum(np.abs(px[0]), np.abs(px[1])) - ZONE)
        land = np.where(safe, R['land'], 0.0)
        zone = np.where(safe & in_zone, R['zone'], 0.0)
        outside = np.where(safe & ~in_zone, -R['outside'] * outside_dist, 0.0)
        flip = np.where(safe & self.flip_req, np.where(self.flip_done, R['flip'], -R['noflip']), 0.0)
        lim = self.limit()
        fast = np.where(safe, R['fast'] * np.maximum(0.0, lim - self.t) / lim, 0.0)
        crash = np.where(collision & ~safe, -R['crash'], 0.0)
        impact = np.where(collision, -R['impact'] * (imp_vx ** 2 + imp_vy ** 2), 0.0)
        tilt = np.where(collision, -R['tilt'] * (1 - np.cos(imp_a)) - R['spin'] * np.abs(imp_w), 0.0)
        bound = np.where((exit_code == 1) | (exit_code == 2), -R['bound'], np.where(exit_code == 3, -R['timeout'], 0.0))
        reward = land + zone + outside + flip + fast + crash + impact + tilt + bound - time_cost - fuel_cost
        info = dict(safe=safe, collision=collision, exit=exit_code, flip_req=self.flip_req.copy(),
                    flip_done=self.flip_done.copy(), t=self.t.copy(), success=safe & (~self.flip_req | self.flip_done),
                    phi0=phi0)
        return reward, done, info

    def shaping(self, phi0, done, gamma):
        phi1 = potential(self.x, self.y, self.vx, self.vy, self.a, self.w, self.flip_req, self.flip_done)
        return gamma * np.where(done, 0.0, phi1) - phi0


# ------------------------------------------------- phân phối trạng thái đầu
def sample_starts(rng, n, cfg, level=1.0):
    """Ngẫu nhiên x, y, góc. level 0→1: học từ dễ tới khó (curriculum theo phân phối
    trạng thái đầu, không phải luật điều khiển). Ở level 1: x ±x_range, cao y_min…y_max,
    góc ±angle_deg, tỷ lệ p_high ca cao (bắt buộc lộn vòng)."""
    lv = float(np.clip(level, 0, 1))
    xr = 1 + (cfg['x_range'] - 1) * lv
    ang = 5 + (cfg['angle_deg'] - 5) * lv
    y_low_max = min(cfg['y_max'], 6 + (H_FLIP - 6) * lv)
    p_high = cfg['p_high'] * max(0.0, 2 * lv - 1)          # ca lộn vòng xuất hiện từ nửa sau curriculum
    x = rng.uniform(-xr, xr, n)
    hi = rng.random(n) < p_high
    y = np.where(hi, rng.uniform(H_FLIP, max(H_FLIP, cfg['y_max']), n), rng.uniform(cfg['y_min'], y_low_max, n))
    a = rng.uniform(-1, 1, n) * ang * math.pi / 180
    return x, y, a


def lcg_starts(count=100, seed=20000, x_range=5.0, y_min=2.5, y_max=23.0, angle_deg=30.0):
    """Bộ test cố định — cùng công thức LCG với JS (RoadsterCore.testStarts)."""
    v = seed & 0xFFFFFFFF
    out = []

    def rnd():
        nonlocal v
        v = (v * 1664525 + 1013904223) & 0xFFFFFFFF
        return v / 4294967296

    for _ in range(count):
        x = rnd() * 2 * x_range - x_range
        y = y_min + rnd() * (y_max - y_min)
        a = (rnd() * 2 - 1) * angle_deg * math.pi / 180
        out.append((x, y, a))
    return out
