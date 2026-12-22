function algebra() {
  let seed = 7291, R = ()=>((seed = (Math.imul(seed, 1664525)+1013904223)>>>0)/4294967296);
  const id = [1, 0, 0, 1], I = n=>Array.from({length:n}, (_, i)=>[i, id, i]), at = n=>Math.floor(R()*n);

  function mul(u, v) {
    let [a, b, c, d] = u, [e, f, g, h] = v, z = c*f+d*h;
    return [(a*e+b*g)/z, (a*f+b*h)/z, (c*e+d*g)/z, 1]
  }

  function merge(X, Y) {
    return Y.map(([s, B, p])=>[X[s][0], mul(B, X[s][1]), p<0?p:X[p][2]])
  }

  function collapse(list, start, end, n) {
    if (end===start) return I(n);
    if (end===start+1) return list[start];
    let mid = (start+end)>>1;
    return merge(collapse(list, start, mid, n), collapse(list, mid, end, n))
  }

  function apply(F, x) {
    return F.map(([s, [a, b, c, d], p])=>[(a*x[s][0]+b)/(c*x[s][0]+d), p<0?p:x[p][1]])
  }

  function direct(ops, start, end, init) {
    let x = init.map(a=>a.slice());
    for (let h = start;h<end;h++) {
      let [op, i, j, v, k] = ops[h];
      if (op===0) x[i][0] = x[j][0];
      if (op===1) {
        let u = x[i][0];
        x[i][0] = x[j][0];
        x[j][0] = u
      }
      if (op===2) x[i][1] = -j-2;
      if (op===3) x[i][1] = -1;
      if (op===4) {
        let u = x[j][0], w = k*(1+u*v);
        x[i][0] = u+(v-u)*w/(1+w)
      }
      if (op===5) x[i][0] = v
    }
    return x
  }

  function action(n, op, i, j, v, k) {
    let y = I(n);
    if (op===0||op===1) y[i][0] = j;
    if (op===1) y[j][0] = i;
    if (op===2) y[i][2] = -j-2;
    if (op===3) y[i][2] = -1;
    if (op===4) {
      y[i][0] = j;
      y[i][1] = [1+k*v*v, k*v, k*v, 1+k]
    }
    if (op===5) y[i][1] = [0, v, 0, 1];
    return y
  }
  let maxError = 0, components = 0, boundaries = 0, bad = 0;

  function compare(a, b) {
    for (let j = 0;j<a.length;j++) {
      let err = Math.abs(a[j][0]-b[j][0]);
      if (!(err<1e-9)||a[j][1]!==b[j][1]) bad++;
      maxError = Math.max(maxError, err);
      components++
    }
  }
  for (let r = 0;r<10000;r++) {
    let n = [4, 8, 16][r%3], t = [1, 2, 7, 16, 33, 128][r%6], ops = [], list = [], init = Array.from({length:n}, ()=>[R()*2-1, -at(n)-2]);
    for (let j = 0;j<t;j++) {
      let a = [at(6), at(n), at(n), R()*2-1, Math.exp(6*R()-3)];
      ops.push(a);
      list.push(action(n, ...a))
    }
    let target = direct(ops, 0, t, init);
    compare(apply(collapse(list, 0, t, n), init), target);
    for (let s of t<=7?Array.from({length:t+1}, (_, z)=>z):[0, at(t), t]) {
      let h = apply(collapse(list, 0, s, n), init);
      compare(direct(ops, s, t, h), target);
      boundaries++
    }
  }
  return {maxError, components, boundaries, bad}
}
module.exports = algebra;
if (require.main===module) console.log(algebra());
