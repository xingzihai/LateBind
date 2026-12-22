function probe(data, mode) {
  const {lab} = require('../src/model.cjs');
  let L = lab(Float64Array), db = L.prepare(data), p = L.init(db, 11, mode), m = L.machine(db, p, mode), x = db.encode('val')[0][1], z = m.run(0, x, true), n = 0, err = 0, per = {}, prefix = [], causal = 0;
  for (let [key, w] of Object.entries(p)) {
    let inds = [];
    for (let i = 0;i<w.length;i++) if (m.grads[key][i]!==0) inds.push(i);
    let worst = 0;
    for (let i of inds.filter((_, j)=>j%Math.ceil(inds.length/48)===0)) {
      let t = w[i];
      w[i] = t+.00002;
      let a = m.run(0, x);
      w[i] = t-.00002;
      let b = m.run(0, x);
      w[i] = t;
      let e = Math.abs((a-b)/.00004-m.grads[key][i]);
      err = Math.max(e, err);
      worst = Math.max(worst, e);
      n++
    }per[key] = worst
  }
  m.run(0, x, false, (j, h)=>prefix[j] = h.slice());
  for (let i = 1;i<x.length;i++) m.run(0, x.slice(0, i), false, (j, h)=> {
    for (let d = 0;d<16;d++) causal = Math.max(causal, Math.abs(prefix[j][d]-h[d]))
  });
  return {mode, params:Object.values(p).reduce((s, v)=>s+v.length, 0), n, err, causal, per}
}
module.exports = probe;
