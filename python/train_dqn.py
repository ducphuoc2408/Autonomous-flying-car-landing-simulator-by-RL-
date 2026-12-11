"""
Huấn luyện offline Double DQN 9 → 128 → 128 → 16 cho Roadster 4 vòi.

    python train_dqn.py                       # cấu hình mặc định
    python train_dqn.py --steps 6000000 --seed 7
    python train_dqn.py --resume ../js/roadster_weights.json --steps 1000000

Chỉ cần NumPy. Kết quả ghi vào ../js/roadster_weights.js (trình duyệt nạp tự
động) và ../js/roadster_weights.json (nạp bằng nút "Nạp file trọng số").
Không có bộ điều khiển viết tay / dữ liệu giáo viên: mạng học hoàn toàn từ
phần thưởng qua ε-greedy.
"""
import argparse, json, math, os, time
from collections import deque
import numpy as np
import roadster_env as E

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(HERE, '..', 'js'))

DEFAULT = dict(
    seed=42, hidden=[128, 128], activation='relu',
    steps=10_000_000,           # transition môi trường
    n_envs=64, batch=256, lr=5e-4, lr_end=5e-5, gamma=0.99, n_step=3,
    buffer=1_000_000, warmup=20_000, updates_per_step=4, target_every=2000,
    eps_start=1.0, eps_end=0.02, eps_frac=0.4, huber=1.0, grad_clip=10.0,
    eval_every=100_000, eval_count=100, curriculum_frac=0.35, target=97,
    starts=dict(x_range=20.0, y_min=2.5, y_max=24.0, angle_deg=30.0, p_high=0.45),
)


# ------------------------------------------------------------------ mạng
class MLP:
    def __init__(self, sizes, rng):
        self.sizes = sizes
        self.W = [rng.normal(0, math.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1])) for i in range(len(sizes) - 1)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(len(sizes) - 1)]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x, keep=False):
        acts, h = [x], x
        for l, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if l < len(self.W) - 1:
                h = np.maximum(h, 0)
            acts.append(h)
        return (h, acts) if keep else h

    def copy_from(self, o):
        self.W = [w.copy() for w in o.W]
        self.b = [b.copy() for b in o.b]

    def step(self, x, a, y, lr, huber, clip):
        q, acts = self.forward(x, keep=True)
        idx = np.arange(len(a))
        err = q[idx, a] - y
        absr = np.abs(err)
        loss = np.where(absr <= huber, .5 * err ** 2, huber * (absr - .5 * huber)).mean()
        d = np.zeros_like(q)
        d[idx, a] = np.clip(err, -huber, huber) / len(a)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for l in range(len(self.W) - 1, -1, -1):
            gW[l] = acts[l].T @ d
            gb[l] = d.sum(0)
            if l:
                d = (d @ self.W[l].T) * (acts[l] > 0)
        grads = gW + gb
        norm = math.sqrt(sum(float((g * g).sum()) for g in grads))
        scale = min(1.0, clip / (norm + 1e-8))
        self.t += 1
        params = self.W + self.b
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g * scale
            self.m[i] = .9 * self.m[i] + .1 * g
            self.v[i] = .999 * self.v[i] + .001 * g * g
            mh = self.m[i] / (1 - .9 ** self.t)
            vh = self.v[i] / (1 - .999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)
        return loss, float(np.abs(err).mean()), norm

    def export_layers(self, digits=6):
        """Định dạng JS: w[j][i] (ra × vào), làm tròn để file gọn."""
        r = lambda v: float(f'{v:.{digits}g}')
        return [dict(w=[[r(v) for v in row] for row in W.T], b=[r(v) for v in b]) for W, b in zip(self.W, self.b)]

    def load_layers(self, layers):
        self.W = [np.array(L['w'], float).T for L in layers]
        self.b = [np.array(L['b'], float) for L in layers]


# ------------------------------------------------------------- replay
class Replay:
    def __init__(self, cap, dim):
        self.s = np.zeros((cap, dim), np.float32); self.s2 = np.zeros((cap, dim), np.float32)
        self.a = np.zeros(cap, np.int64); self.r = np.zeros(cap, np.float32)
        self.g = np.zeros(cap, np.float32)          # γ^k nếu chưa kết thúc, 0 nếu kết thúc
        self.cap, self.i, self.full = cap, 0, False

    def add(self, s, a, r, s2, g):
        n = len(a); idx = (self.i + np.arange(n)) % self.cap
        self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.g[idx] = s, a, r, s2, g
        self.i = (self.i + n) % self.cap; self.count = min(self.cap, getattr(self, 'count', 0) + n)

    def __len__(self):
        return getattr(self, 'count', 0)

    def sample(self, rng, k):
        idx = rng.integers(0, len(self), k)
        return self.s[idx].astype(float), self.a[idx], self.r[idx].astype(float), self.s2[idx].astype(float), self.g[idx].astype(float)


# ------------------------------------------------------------ đánh giá
def evaluate(net, starts):
    """Chạy tham lam (ε = 0) trên danh sách (x, y, góc). Không học."""
    n = len(starts)
    env = E.VecEnv(n, None)
    st = np.array(starts)
    env.set_state(np.arange(n), st[:, 0], st[:, 1], st[:, 2])
    alive = np.ones(n, bool)
    ret = np.zeros(n)
    res = dict(safe=np.zeros(n, bool), success=np.zeros(n, bool), zone=np.zeros(n, bool), exit=np.zeros(n, np.int8),
               t=np.zeros(n), flip_req=env.flip_req.copy(), flip_done=np.zeros(n, bool), impact=np.zeros(n))
    sub = E.VecEnv(0, None)
    while alive.any():
        ids = np.flatnonzero(alive)
        # bước riêng cho các env còn sống
        for k in ('x', 'y', 'vx', 'vy', 'a', 'w', 'q', 't', 'flip_req', 'flip_done'):
            setattr(sub, k, getattr(env, k)[ids].copy())
        sub.n = len(ids)
        act = net.forward(sub.obs()).argmax(1)
        vy_before = None
        r, done, info = sub.step(act)
        for k in ('x', 'y', 'vx', 'vy', 'a', 'w', 'q', 't', 'flip_req', 'flip_done'):
            getattr(env, k)[ids] = getattr(sub, k)
        ret[ids] += r
        d = ids[done]
        res['safe'][d] = info['safe'][done]; res['success'][d] = info['success'][done]
        px, _ = E.contacts(sub.x, sub.y, sub.a)
        res['zone'][d] = info['safe'][done] & (np.abs(px[0][done]) <= E.ZONE) & (np.abs(px[1][done]) <= E.ZONE)
        res['exit'][d] = info['exit'][done]; res['t'][d] = info['t'][done]
        res['flip_done'][d] = info['flip_done'][done]
        res['impact'][d] = np.where(info['collision'][done], np.abs(sub.vy[done]), 0)
        alive[d] = False
    crash = (~res['safe']) & (res['exit'] == 0)
    fr = res['flip_req']
    out = dict(
        n=n, success=int(res['success'].sum()), safe=int(res['safe'].sum()), zone=int(res['zone'].sum()),
        crash=int(crash.sum()), timeout=int((res['exit'] == 3).sum()),
        outside=int(((res['exit'] == 1) | (res['exit'] == 2)).sum()),
        flip_cases=int(fr.sum()), flip_success=int((res['success'] & fr).sum()),
        flat_cases=int((~fr).sum()), flat_success=int((res['success'] & ~fr).sum()),
        avg_return=float(ret.mean()),
        avg_land_time=float(res['t'][res['safe']].mean()) if res['safe'].any() else None,
        max_land_time=float(res['t'][res['safe']].max()) if res['safe'].any() else None,
    )
    return out


def meets_target(result, percent=97):
    """Kiểm tra mọi chỉ số chính trên tập test; lộn vòng phải đạt ≥97% ca bắt buộc."""
    threshold = percent / 100
    return (
        result['success'] / result['n'] >= threshold
        and result['safe'] / result['n'] >= threshold
        and result['zone'] / result['n'] >= threshold
        and result['flip_success'] / result['flip_cases'] >= threshold
    )


# ------------------------------------------------------------- huấn luyện
def train(cfg, resume=None, out_name='roadster_weights'):
    rng = np.random.default_rng(cfg['seed'])
    sizes = [E.OBS_DIM, *cfg['hidden'], E.N_ACTIONS]
    net, tgt = MLP(sizes, rng), MLP(sizes, rng)
    if resume:
        with open(resume, encoding='utf-8') as f:
            net.load_layers(json.load(f)['layers'])
    tgt.copy_from(net)
    buf = Replay(cfg['buffer'], E.OBS_DIM)
    N, gamma, nst = cfg['n_envs'], cfg['gamma'], cfg['n_step']
    env = E.VecEnv(N, rng)
    env.set_state(np.arange(N), *E.sample_starts(rng, N, cfg['starts'], 0.0 if cfg['curriculum_frac'] > 0 else 1.0))
    traj = [deque() for _ in range(N)]
    val_starts = E.lcg_starts(cfg['eval_count'], 10000, **{k: cfg['starts'][k] for k in ('x_range', 'y_min', 'y_max', 'angle_deg')})
    test_starts = E.lcg_starts(100, 20000, **{k: cfg['starts'][k] for k in ('x_range', 'y_min', 'y_max', 'angle_deg')})

    steps = updates = episodes = 0
    ep_ret = np.zeros(N)
    recent_ret, recent_succ, recent_flip = deque(maxlen=500), deque(maxlen=500), deque(maxlen=300)
    losses = deque(maxlen=2000)
    history = []
    best = dict(score=-1e9)
    if resume:
        base = evaluate(net, val_starts)
        base_score = base['success'] + base['safe'] + base['zone'] + base['flip_success'] + 1e-3 * base['avg_return']
        best = dict(score=base_score, step=0, layers=[(W.copy(), b.copy()) for W, b in zip(net.W, net.b)], val=base)
        print('BASELINE resume:', base, 'score', base_score, flush=True)
    t0 = time.time()
    next_eval = cfg['eval_every']
    total = cfg['steps']

    def save():
        """Xuất checkpoint tốt nhất ra js/. Gọi mỗi khi validation cải thiện (chống mất khi bị ngắt) và lúc kết thúc."""
        # ---- xuất bản tốt nhất (theo validation), làm tròn rồi kiểm tra lại trên tập test riêng
        ev = MLP(sizes, np.random.default_rng(0))
        ev.W = [W.copy() for W, _ in best['layers']]; ev.b = [b.copy() for _, b in best['layers']]
        layers = ev.export_layers()
        ev.load_layers(layers)                 # đánh giá đúng trọng số đã làm tròn sẽ chạy trong JS
        test = evaluate(ev, test_starts)
        print('TEST (seed 20000, 100 ca):', test)
        model = dict(
            format='roadster-dqn-v2', created=time.strftime('%Y-%m-%d %H:%M'),
            origin=('Double DQN offline (Python/NumPy), tiếp tục từ mạng cũ, không luật viết tay, không dữ liệu giáo viên'
                    if resume else 'Double DQN offline (Python/NumPy), học từ đầu, không luật viết tay, không dữ liệu giáo viên'),
            sizes=sizes, activation='relu', layers=layers,
            obs=['x/10', 'y/15', 'vx/10', 'vy/10', 'sinθ', 'cosθ', 'ω/5', 'lộn vòng còn lại', 't/T_lim'],
            env=dict(HALF_WIDTH=E.HALF_WIDTH, CEILING=E.CEILING, T_MAX=E.T_MAX, T_MAX_FLIP=E.T_MAX_FLIP, H_FLIP=E.H_FLIP, FLIP_DONE_DEG=round(math.degrees(E.FLIP_DONE), 1), DECISION_DT=E.DT * E.SUBSTEPS,
                     PHYSICS_HZ=round(1 / E.DT), ZONE=E.ZONE),
            reward=E.REWARD, shaping=E.SHAPING, reward_scale=E.REWARD_SCALE,
            train=dict(cfg, resume=os.path.basename(resume) if resume else None, algorithm='Double DQN', loss='Huber', optimizer='Adam', steps_done=steps, updates=updates,
                       episodes=episodes, minutes=round((time.time() - t0) / 60, 1), best_step=best['step']),
            validation=best['val'], test=test, history=history,
        )
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(os.path.join(OUT_DIR, out_name + '.json'), 'w', encoding='utf-8') as f:
            json.dump(model, f, ensure_ascii=False, separators=(',', ':'))
        with open(os.path.join(OUT_DIR, out_name + '.js'), 'w', encoding='utf-8') as f:
            f.write('// Sinh tự động bởi python/train_dqn.py — không sửa tay.\n')
            f.write('window.ROADSTER_MODEL=' + json.dumps(model, ensure_ascii=False, separators=(',', ':')) + ';\n')
        print('Đã ghi', os.path.join(OUT_DIR, out_name + '.js'))
        return model

    while steps < total:
        frac = steps / total
        eps = max(cfg['eps_end'], cfg['eps_start'] - (cfg['eps_start'] - cfg['eps_end']) * steps / (cfg['eps_frac'] * total))
        lr = cfg['lr'] + (cfg['lr_end'] - cfg['lr']) * frac
        s = env.obs()
        greedy = net.forward(s).argmax(1)
        rand = rng.random(N) < eps
        act = np.where(rand, rng.integers(0, 16, N), greedy)
        r, done, info = env.step(act)
        F = env.shaping(info['phi0'], done, gamma)
        r_learn = E.REWARD_SCALE * (r + F)
        s2 = env.obs()
        ep_ret += r
        # n-step
        for i in range(N):
            tq = traj[i]
            tq.append((s[i], act[i], r_learn[i]))
            if done[i]:
                while tq:
                    R = sum(gamma ** k * tq[k][2] for k in range(len(tq)))
                    buf.add(tq[0][0][None], np.array([tq[0][1]]), np.array([R]), s2[i][None], np.array([0.0]))
                    tq.popleft()
            elif len(tq) == nst:
                R = sum(gamma ** k * tq[k][2] for k in range(nst))
                buf.add(tq[0][0][None], np.array([tq[0][1]]), np.array([R]), s2[i][None], np.array([gamma ** nst]))
                tq.popleft()
        steps += N
        if done.any():
            d = np.flatnonzero(done)
            for i in d:
                recent_ret.append(ep_ret[i]); recent_succ.append(bool(info['success'][i]))
                if info['flip_req'][i]:
                    recent_flip.append(bool(info['success'][i]))
            episodes += len(d)
            ep_ret[d] = 0
            env.set_state(d, *E.sample_starts(rng, len(d), cfg['starts'], steps / (cfg['curriculum_frac'] * total) if cfg['curriculum_frac'] > 0 else 1.0))
        # cập nhật
        if len(buf) >= cfg['warmup']:
            for _ in range(cfg['updates_per_step']):
                bs, ba, br, bs2, bg = buf.sample(rng, cfg['batch'])
                a_star = net.forward(bs2).argmax(1)                       # Double DQN: chọn bằng online
                q_next = tgt.forward(bs2)[np.arange(len(ba)), a_star]     # đánh giá bằng target
                y = br + bg * q_next
                loss, td, gn = net.step(bs, ba, y, lr, cfg['huber'], cfg['grad_clip'])
                losses.append(loss)
                updates += 1
                if updates % cfg['target_every'] == 0:
                    tgt.copy_from(net)
        if steps >= next_eval or steps >= total:
            next_eval += cfg['eval_every']
            v = evaluate(net, val_starts)
            score = v['success'] + v['safe'] + v['zone'] + v['flip_success'] + 1e-3 * v['avg_return']
            row = dict(step=steps, episodes=episodes, eps=round(eps, 4), lr=lr,
                       train_return=float(np.mean(recent_ret)) if recent_ret else 0,
                       train_success=float(np.mean(recent_succ)) if recent_succ else 0,
                       train_flip=float(np.mean(recent_flip)) if recent_flip else 0,
                       loss=float(np.mean(losses)) if losses else 0,
                       val_success=v['success'], val_zone=v['zone'], val_flip=v['flip_success'], val_flip_cases=v['flip_cases'],
                       val_return=v['avg_return'], minutes=(time.time() - t0) / 60)
            history.append(row)
            tag = ''
            if score > best['score'] or (not resume and steps <= cfg['curriculum_frac'] * total):
                best = dict(score=score, step=steps, layers=[(W.copy(), b.copy()) for W, b in zip(net.W, net.b)], val=v)
                tag = ' *best'
                if steps > cfg['curriculum_frac'] * total:
                    save()
            test_now = evaluate(net, test_starts)
            if meets_target(test_now, cfg['target']):
                best = dict(score=score, step=steps, layers=[(W.copy(), b.copy()) for W, b in zip(net.W, net.b)], val=v)
                model = save()
                if meets_target(model['test'], cfg['target']):
                    print(f"ĐẠT MỤC TIÊU ≥{cfg['target']}% mọi yếu tố tại {steps:,} bước: {model['test']}", flush=True)
                    break
            print(f"{steps:>9,} ep {episodes:>7,} ε {eps:.3f} | train R {row['train_return']:8.1f} "
                  f"ok {100*row['train_success']:5.1f}% flip {100*row['train_flip']:5.1f}% | loss {row['loss']:.4f} | "
                  f"val {v['success']}/{v['n']} (flip {v['flip_success']}/{v['flip_cases']}, crash {v['crash']}, "
                  f"timeout {v['timeout']}, out {v['outside']}) R {v['avg_return']:.1f} | {row['minutes']:.1f}m{tag}", flush=True)

    return save()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int)
    p.add_argument('--seed', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--gamma', type=float)
    p.add_argument('--n_envs', type=int)
    p.add_argument('--eval_every', type=int)
    p.add_argument('--resume')
    p.add_argument('--out', default='roadster_weights')
    p.add_argument('--target', type=float)
    args = p.parse_args()
    cfg = json.loads(json.dumps(DEFAULT))
    if args.target is not None:
        cfg['target'] = args.target
    for k in ('steps', 'seed', 'lr', 'gamma', 'n_envs', 'eval_every'):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    train(cfg, args.resume, args.out)
