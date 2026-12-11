/* Mạng Q chỉ để suy luận (trọng số train offline bằng python/train_dqn.py).
 * layers[l].w[j][i]: trọng số từ nút i lớp trước tới nút j; ReLU ở lớp ẩn, tuyến tính ở đầu ra. */
(function (root) {
  'use strict';
  class QPolicy {
    constructor(model) {
      if (!model || !Array.isArray(model.sizes) || !Array.isArray(model.layers)) throw Error('File trọng số không hợp lệ.');
      if (model.sizes[0] !== 9 || model.sizes.at(-1) !== 16) throw Error('Cần mạng 9 → … → 16, nhận ' + model.sizes.join(' → '));
      model.layers.forEach((L, l) => {
        if (L.w.length !== model.sizes[l + 1] || L.w[0].length !== model.sizes[l] || L.b.length !== model.sizes[l + 1])
          throw Error('Kích thước lớp ' + (l + 1) + ' không khớp sizes.');
      });
      this.model = model;
      this.sizes = model.sizes.slice();
      this.activation = model.activation || 'relu';
      // Lưu dạng Float64Array phẳng để suy luận nhanh.
      this.layers = model.layers.map(L => ({ w: L.w, b: L.b, flat: Float64Array.from(L.w.flat()), nIn: L.w[0].length, nOut: L.b.length }));
    }
    /** Trả về {q, acts, zs}; acts[0] là đầu vào, acts.at(-1) = Q(s,·). */
    forward(x) {
      const acts = [Array.from(x)], zs = [];
      for (let l = 0; l < this.layers.length; l++) {
        const L = this.layers[l], prev = acts[l], z = new Array(L.nOut), out = new Array(L.nOut), last = l === this.layers.length - 1;
        for (let j = 0; j < L.nOut; j++) {
          let sum = L.b[j];
          const o = j * L.nIn;
          for (let i = 0; i < L.nIn; i++) sum += L.flat[o + i] * prev[i];
          z[j] = sum;
          out[j] = last ? sum : this.activation === 'relu' ? (sum > 0 ? sum : 0) : Math.tanh(sum);
        }
        zs.push(z); acts.push(out);
      }
      return { q: acts.at(-1), acts, zs };
    }
    act(x) { const q = this.forward(x).q; let best = 0; for (let i = 1; i < q.length; i++) if (q[i] > q[best]) best = i; return best; }
  }
  if (typeof module !== 'undefined' && module.exports) module.exports = { QPolicy }; else root.QPolicy = QPolicy;
})(typeof window !== 'undefined' ? window : globalThis);
