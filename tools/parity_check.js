// node tools/parity_check.js [js/roadster_weights.json]
// Chạy mạng đã train trên 100 trạng thái test (LCG seed 20000) bằng chính lõi JS
// của giao diện, in kết quả từng lượt dạng JSON để python/check_parity.py so khớp.
const path = require('path'), fs = require('fs');
const C = require('../js/roadster_core.js'), { QPolicy } = require('../js/roadster_policy.js');
const file = process.argv.slice(2).find(a => !a.startsWith('--')) || path.join(__dirname, '..', 'js', 'roadster_weights.json');
const model = JSON.parse(fs.readFileSync(file, 'utf8'));
const net = new QPolicy(model), st = model.train?.starts || {};
const out = C.testStarts(100, 20000, st).map(([x, y, a]) => {
  const z = C.makeState(x, y, a); let tr, ret = 0, n = 0;
  do { tr = C.decisionStep(z, net.act(C.obs(z)), model.train?.gamma ?? .99); ret += tr.r; n++; } while (!tr.done);
  return { success: tr.success, safe: tr.safe, exit: tr.end.exit || (tr.safe ? 'landed' : 'crash'), t: +z.time.toFixed(4), x: +z.x.toFixed(4), ret: +ret.toFixed(3), steps: n, flipReq: z.flipReq, flipDone: z.flipDone };
});
if (process.argv.includes('--summary')) {
  const s = out.filter(o => o.success).length;
  console.log(`JS: ${s}/100 thành công · lộn vòng ${out.filter(o => o.flipReq && o.success).length}/${out.filter(o => o.flipReq).length}`);
} else console.log(JSON.stringify(out));
