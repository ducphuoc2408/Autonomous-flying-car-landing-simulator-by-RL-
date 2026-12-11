"""So khớp Python ↔ JS: chạy cùng mạng, cùng 100 trạng thái test bằng cả hai lõi.

    python check_parity.py [../js/roadster_weights.json]
Cần Node.js. Báo số lượt có kết cục khác nhau và sai lệch thời gian/vị trí lớn nhất.
"""
import json, os, subprocess, sys
import numpy as np
import roadster_env as E
from train_dqn import MLP

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'js', 'roadster_weights.json')
model = json.load(open(path, encoding='utf-8'))
net = MLP(model['sizes'], np.random.default_rng(0)); net.load_layers(model['layers'])
st = model['train']['starts']
starts = E.lcg_starts(100, 20000, **{k: st[k] for k in ('x_range', 'y_min', 'y_max', 'angle_deg')})
names = {0: None, 1: 'too_high', 2: 'outside', 3: 'timeout'}
py = []
for x, y, a in starts:
    env = E.VecEnv(1, None); env.set_state(np.arange(1), np.array([x]), np.array([y]), np.array([a]))
    ret, n = 0.0, 0
    while True:
        r, done, info = env.step(net.forward(env.obs()).argmax(1)); ret += r[0]; n += 1
        if done[0]:
            break
    ex = names[int(info['exit'][0])] or ('landed' if info['safe'][0] else 'crash')
    py.append(dict(success=bool(info['success'][0]), exit=ex, t=float(env.t[0]), x=float(env.x[0]), ret=ret, steps=n))
js = json.loads(subprocess.check_output(['node', os.path.join(HERE, '..', 'tools', 'parity_check.js'), path]))
diff = [i for i in range(100) if py[i]['exit'] != js[i]['exit'] or py[i]['steps'] != js[i]['steps']]
print(f"Python: {sum(p['success'] for p in py)}/100 · JS: {sum(j['success'] for j in js)}/100 · khác kết cục/số bước: {len(diff)} lượt")
print('Sai lệch lớn nhất: thời gian %.2e s, x %.2e m, return %.2e' % (
    max(abs(p['t'] - j['t']) for p, j in zip(py, js)), max(abs(p['x'] - j['x']) for p, j in zip(py, js)),
    max(abs(p['ret'] - j['ret']) for p, j in zip(py, js))))
for i in diff[:10]:
    print('  lượt', i, 'py', py[i], 'js', js[i])
