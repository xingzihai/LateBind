function bench(cfg, emit) {
  const F = Float64Array, I = Int32Array;
  let rand = ()=>((seed = (Math.imul(seed, 1664525)+1013904223)>>>0)/4294967296), seed = cfg.seed;
  const now = typeof performance==='undefined'?Date.now:()=>performance.now();
  let sink = 0;
  const N = cfg.N, T = cfg.T, K = cfg.K, Q = cfg.Q;
  const src = new I(T), dst = new I(T), c = new F(T), k = new F(T), ini = new F(N*K), h = new F(N*K), out = new F(Q*K);
  const a = new F(N), b = new F(N), d = new F(N), f = new F(N), who = new I(N), live = new I(N), path = new I(T);
  const ca = new F(T), cb = new F(T), cd = new F(T);
  let size = 0;

  function reset() {
    for (let t = 0;t<T;t++) {
      src[t] = Math.floor(rand()*N);
      dst[t] = Math.floor(rand()*N);
      k[t] = Math.exp(rand()*4-2);
      c[t] = rand()*2-1
    }
    for (let j = 0;j<ini.length;j++) ini[j] = rand()*2-1
  }

  function trace() {
    live.fill(0);
    live.fill(1, 0, Q);
    size = 0;
    for (let t = T-1;t>=0;t--) if (live[dst[t]]) {
      path[size++] = t;
      live[dst[t]] = 0;
      live[src[t]] = 1
    }
    return size
  }
  // Normalize each composed projective map by its bottom-right element.
  function summarize(all) {
    for (let i = 0;i<N;i++) {
      a[i] = f[i] = 1;
      b[i] = d[i] = 0;
      who[i] = i
    }
    let len = all?T:trace();
    for (let x = 0;x<len;x++) {
      let t = all?x:path[len-1-x], i = src[t], j = dst[t], B = k[t]*c[t], A = 1+B*c[t], C = 1+k[t];
      let aa = A*a[i]+B*d[i], bb = A*b[i]+B*f[i], dd = B*a[i]+C*d[i], ff = B*b[i]+C*f[i];
      a[j] = aa/ff;
      b[j] = bb/ff;
      d[j] = dd/ff;
      f[j] = 1;
      who[j] = who[i]
    }
    return a[0]+b[0]
  }

  function bind() {
    for (let i = 0;i<Q;i++) for (let x = 0;x<K;x++) {
      let v = ini[who[i]*K+x];
      out[i*K+x] = (v*a[i]+b[i])/(v*d[i]+1)
    }
    return out[0]
  }

  function prepare() {
    trace();
    for (let u = 0;u<size;u++) {
      let t = path[u];
      cb[t] = k[t]*c[t];
      ca[t] = 1+cb[t]*c[t];
      cd[t] = 1+k[t]
    }
    return size
  }

  function replay(all, coeff) {
    h.set(ini);
    let len = all?T:size;
    for (let x = 0;x<len;x++) {
      let t = all?x:path[len-1-x], i = src[t]*K, j = dst[t]*K;
      if (coeff) {
        let A = ca[t], B = cb[t], C = cd[t];
        for (let m = 0;m<K;m++) {
          let v = h[i+m];
          h[j+m] = (A*v+B)/(B*v+C)
        }
      }else {
        let z = c[t], s = k[t];
        for (let m = 0;m<K;m++) {
          let v = h[i+m], r = s*(1+z*v);
          h[j+m] = v+(z-v)*(r/(1+r))
        }
      }
    }
    for (let i = 0;i<Q*K;i++) out[i] = h[i];
    return out[0]
  }
  const alg = {replay:[null, ()=>replay(true, false)], trace:[trace, ()=>replay(false, false)], coeff:[prepare, ()=>replay(false, true)], summary:[()=>summarize(true), bind], targeted:[()=>summarize(false), bind]};
  if (Q===1) {
    function single(combine) {
      let A = 1, B = 0, C = 0, E = 1, i = 0;
      size = 0;
      for (let t = T-1;t>=0;t--) if (dst[t]===i) {
        i = src[t];
        path[size++] = t;
        if (combine) {
          let v = k[t]*c[t], u = 1+v*c[t], w = 1+k[t], z = C*v+E*w;
          let x = A*u+B*v, y = A*v+B*w;
          C = (C*u+E*v)/z;
          E = 1;
          A = x/z;
          B = y/z
        }
      }
      a[0] = A;
      b[0] = B;
      d[0] = C;
      who[0] = i;
      return size+A
    }

    function walk() {
      for (let x = 0;x<K;x++) {
        let v = ini[who[0]*K+x];
        for (let j = size-1;j>=0;j--) {
          let t = path[j], r = k[t]*(1+v*c[t]);
          v+=(c[t]-v)*(r/(1+r))
        }
        out[x] = v
      }return out[0]
    }
    alg.one = [()=>single(false), walk];
    alg.oneSummary = [()=>single(true), bind]
  }

  function measure(fn, n) {
    if (!fn) return 0;
    let s = now();
    for (let i = 0;i<n;i++) sink+=fn();
    return (now()-s)*1000000/n
  }

  function tune(fn) {
    if (!fn) return 1;
    let n = 1;
    for (;;) {
      let t = measure(fn, n)*n*1e-6;
      if (t>=2||n>32768) return Math.max(1, Math.round(n*cfg.ms/Math.max(1, t)));
      n*=4
    }
  }
  let reps = {}, keys = Object.keys(alg), rows = [], err = 0;
  reset();
  for (let key of keys) reps[key] = alg[key].map(tune);
  for (let i = -cfg.warm;i<cfg.n;i++) {
    reset();
    replay(true, false);
    let ref = out.slice();
    for (let j = keys.length-1;j>0;j--) {
      let l = Math.floor(rand()*(j+1));
      [keys[j], keys[l]] = [keys[l], keys[j]]
    }
    for (let key of keys) {
      let [pre, post] = alg[key], P = measure(pre, reps[key][0]), B = measure(post, reps[key][1]);
      for (let x = 0;x<Q*K;x++) err = Math.max(err, Math.abs(ref[x]-out[x]));
      if (!(err<1e-9)) throw Error('mismatch');
      if (i>=0) rows.push([i, key, P, B])
    }
  }
  if (!Number.isFinite(sink)) throw Error();
  return {cfg, reps, err, rows}
}

function suite() {
  const configs = [[128, 2048, 1, 1], [128, 2048, 128, 1], [128, 2048, 128, 2], [128, 2048, 128, 4], [128, 2048, 128, 8], [128, 2048, 128, 16], [128, 2048, 128, 32], [128, 2048, 128, 64], [8, 128, 1, 1], [32, 512, 1, 1], [512, 8192, 1, 1], [128, 2048, 8, 1], [128, 8192, 128, 8]];
  return configs.map(([N, T, Q, K], i)=> {
    let cfg = {N, T, Q, K, warm:4, ms:i===0?32:12};
    let cal = bench({...cfg, n:11, seed:4081+i});
    let r = bench({...cfg, n:i===0?81:41, seed:93131+i});
    return {cal, r}
  })
}

function metrics(suite) {
  const q = (v, p = .5)=>v.slice().sort((a, b)=>a-b)[Math.round((v.length-1)*p)]/1000;
  return suite.map(({cal, r})=> {
    let c = q(cal.rows.filter(a=>a[1]==='replay').map(a=>a[3])), D = {};
    for (let key of Object.keys(r.reps)) {
      let rows = r.rows.filter(z=>z[1]===key);
      let times = [0, .5, 1, 2].map(f=> {
        let v = rows.map(z=>Math.max(c*1000*f, z[2])+z[3]);
        return [q(v), q(v, .95)]
      });
      D[key] = {times, prep:q(rows.map(z=>z[2])), post:q(rows.map(z=>z[3]))}
    }
    return {cfg:r.cfg, ref:c, err:r.err, D}
  })
}
module.exports = {bench, metrics};
if (require.main===module) {
  const raw = suite();
  console.log(JSON.stringify(metrics(raw)));
  require("node:fs").writeFileSync("latency-raw.json", JSON.stringify(raw));
}
