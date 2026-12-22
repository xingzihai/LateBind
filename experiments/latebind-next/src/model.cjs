// One shared numerical core for all six variants. FP64 is used by the gradient test.
function lab(F = Float32Array) {
  const D = 16, V = 4096, forms = ["五言四句", "七言四句", "五言八句", "七言八句"], width = [6, 8, 6, 8], length = [24, 32, 48, 64];

  function random(seed) {
    return ()=> {
      seed = (Math.imul(1664525, seed)+1013904223)>>>0;
      return seed/4294967296
    }
  }
  // Huffman leaves are vocabulary indices + V. Build on training text only.
  function prepare(data) {
    let freq = new Map;
    for (let s of data.train.flat()) for (let c of s) freq.set(c, (freq.get(c)||0)+1);
    let all = [...freq].sort((a, b)=>b[1]-a[1]);
    let vocab = ["^", "□", ...all.slice(0, V-2).map(x=>x[0])];
    let id = new Map(vocab.map((c, j)=>[c, j])), counts = new Float64Array(V*2);
    counts.fill(.1, V);
    for (let [c, n] of all) counts[V+(id.get(c)??1)]+=n;
    let left = [], right = [], parent = [], side = [], bias = new F(V);
    let leaves = Array.from({length:V}, (_, i)=>i+V).sort((a, b)=>counts[b]-counts[a]||b-a), queue = [];
    for (let n = V-1;n;n--) {
      function pop() {
        return queue.length&&(!leaves.length||counts[queue[0]]<counts[leaves.at(-1)])?queue.shift():leaves.pop()
      }
      let a = left[n] = pop(), b = right[n] = pop();
      parent[a] = parent[b] = n;
      side[a] = 0;
      side[b] = 1;
      counts[n] = counts[a]+counts[b];
      bias[n] = Math.log(counts[b]/counts[a]);
      queue.push(n)
    }
    let paths = [];
    for (let m = 0;m<V;m++) {
      let path = [];
      for (let j = m+V;j>1;j = parent[j]) path.push(parent[j], side[j]);
      paths.push(path)
    }

    function encode(key) {
      let out = [];
      for (let f = 0;f<4;f++) for (let line of data[key][f]) {
        let codes = Int32Array.from([...line], c=>id.get(c)??1);
        if (codes.length!==length[f]) throw Error('length '+line);
        out.push([f, codes])
      }return out
    }
    return {vocab, id, left, right, bias, paths, encode};
  }

  function init(db, seed, mode) {
    const rand = random(seed), std = .25, N = V*D, L = (64+4)*D;
    const p = {};
    for (let [key, n, s] of [['v', N, std], ['o', N, std], ['g', N, .1], ['b', V, 0], ['p', L, .05]]) {
      let w = p[key] = new F(n);
      for (let j = 0;j<n;j++) w[j] = s*(rand()+rand()+rand()-1.5)*2
    }
    p.b.set(db.bias);
    for (let j = 0;j<N;j++) p.g[j]-=1.0;
    if (mode==='att') {
      p.q = new F(N);
      for (let j = 0;j<N;j++) {
        p.q[j] = rand()-.5;
        p.g[j] = (rand()-.5)
      }
    }
    if ((mode==='read'||mode==='near')) p.r = new F(N);
    return p
  }

  function machine(db, p, mode, training = true, opt = null) {
    const pre = (mode==='read'||mode==='near'), beta = new F(64*D);
    const att = mode==='att', n = 64*D;
    let H = new F(n), X = new F(n), G = new F(n), Y = new F(n), A = new F(4*64*64), dh = new F(n), dv = new F(n);
    let prev = new Int32Array(64), dep = new Int32Array(64*4), keys = Object.keys(p);
    let grads = {}, sums = opt||{}, used = new Int32Array(V*5), mark = new Uint8Array(V*5), nu = 0;
    if (training) for (let k of keys) {
      grads[k] = new F(p[k].length);
      if (!opt) sums[k] = new F(p[k].length).fill(.15)
    }

    function touch(i) {
      if (!mark[i]) {
        mark[i] = 1;
        used[nu++] = i
      }
    }
    // Sparse AdaGrad. Visit each touched parameter row once per batch.
    function step(eta) {
      for (let h = 0;h<nu;h++) {
        let row = used[h];
        mark[row] = 0;
        let group = row>>>12, base = (row&4095)*D;
        if (group===1) {
          let b = row&4095, g = grads.b[b];
          sums.b[b]+=g*g;
          p.b[b]-=eta*g/Math.sqrt(sums.b[b]);
          grads.b[b] = 0
        }
        for (let key of group===0?(pre?['v', 'g', 'r']:att?['v', 'g', 'q']:['v', 'g']):group===1?['o']:['p']) {
          const x = p[key], d = grads[key], a = sums[key];
          for (let j = base;j<base+D;j++) {
            let g = d[j];
            a[j]+=g*g;
            x[j]-=eta*g/Math.sqrt(a[j]);
            d[j] = 0
          }
        }
      }
      nu = 0
    }
    // Input at t is y[t-1]. Skip punctuation targets but propagate state through them.
    function run(f, y, back = false, details = null) {
      let T = y.length, w = width[f], fp = (64+f)*D, loss = 0;
      let {g, v, q, o, b, p:pos} = p;
      let lag = mode==='local'||mode==='near'?[1, 1, 1, 1]:mode==='offset'?[1, 2, w-3, 2*w-3]:[1, 2, w-1, 2*w-1];
      if (back) {
        dh.fill(0);
        dv.fill(0);
        touch(2*V+64+f)
      }
      for (let t = 0;t<T;t++) {
        let sym = t?y[t-1]:0, r = prev[t] = sym*D, m = t*D;
        if (back) {
          touch(sym);
          touch(2*V+t)
        }
        for (let j = 0;j<D;j++) X[m+j] = Math.tanh(v[r+j]);
        if (att) {
          for (let a = 0;a<4;a++) {
            let j = a*4, ai = (t*4+a)*64, z = 0, max = -Infinity, center = lag[a], c = a<2?.8:1.3;
            for (let i = 0;i<=t;i++) {
              let s = 0, base = prev[i]+j;
              for (let u = 0;u<4;u++) s+=q[r+j+u]*g[base+u];
              A[ai+i] = s = .5*s-c*Math.abs(t-i-center);
              if (s>max) max = s
            }
            for (let i = 0;i<=t;i++) z+=A[ai+i] = Math.exp(A[ai+i]-max);
            for (let u = 0;u<4;u++) H[m+j+u] = 0;
            for (let i = 0;i<=t;i++) {
              let pr = A[ai+i]/=z;
              for (let u = 0;u<4;u++) H[m+j+u]+=pr*X[i*D+j+u]
            }
          }
        }else {
          for (let a = 0;a<4;a++) {
            let s = dep[t*4+a] = (t-lag[a])*D;
            for (let j = 4*a;j<4*a+4;j++) {
              let u = m+j, alpha = G[u] = 1/(1+Math.exp(-g[r+j]));
              H[u] = alpha*(s>=0?H[s+j]:0)+(1-alpha)*X[u]
            }
          }
        }
        for (let j = 0;j<D;j++) {
          let z = H[m+j];
          if (pre) {
            let s = dep[t*4+(j>>2)];
            let u = beta[m+j] = 1/(1+Math.exp(-p.r[r+j]));
            z = s>=0?u*H[s+j]:0
          }Y[m+j] = X[m+j]+z+pos[m+j]+pos[fp+j]
        }
        if ((t+1)%w===0) continue;
        let path = db.paths[y[t]], nll = 0;
        for (let l = 0;l<path.length;l+=2) {
          let node = path[l], target = path[l+1], off = node*D, s = b[node];
          for (let j = 0;j<D;j++) s+=o[off+j]*Y[m+j];
          let a = Math.exp(target?-s:s);
          nll+=Math.log1p(a);
          if (back) {
            let d = (target?-1:1)*a/(1+a);
            touch(V+node);
            grads.b[node]+=d;
            for (let j = 0;j<D;j++) {
              dh[m+j]+=d*o[off+j];
              grads.o[off+j]+=d*Y[m+j]
            }
          }
        }
        loss+=nll;
        if (details) details(t, Y.subarray(m, m+D), nll)
      }
      if (back) {
        for (let i = 0;i<T*D;i++) {
          // Separate the residual path from future state gradients for read/near.
          let z = dv[i] = dh[i];
          if (pre) dh[i] = 0;
          grads.p[i]+=z;
          grads.p[fp+(i%D)]+=z
        }
        for (let t = T-1;t>=0;t--) {
          let m = t*D, r = prev[t];
          if (att) {
            for (let a = 0;a<4;a++) {
              let j = a*4, ai = (t*4+a)*64;
              for (let i = 0;i<=t;i++) {
                let pr = A[ai+i], s = 0;
                for (let u = 0;u<4;u++) {
                  let ix = m+j+u;
                  s+=dh[ix]*(X[i*D+j+u]-H[ix]);
                  dv[i*D+j+u]+=pr*dh[ix]
                }
                let d = .5*pr*s;
                for (let u = 0;u<4;u++) {
                  let ix = prev[i]+j+u;
                  grads.g[ix]+=d*q[r+j+u];
                  grads.q[r+j+u]+=d*g[ix]
                }
              }
            }
          }else {
            for (let j = 0;j<D;j++) {
              let u = m+j, s = dep[t*4+(j>>2)], d = dh[u], alpha = G[u];
              grads.g[r+j]+=d*alpha*(1-alpha)*((s>=0?H[s+j]:0)-X[u]);
              if (s>=0) {
                dh[s+j]+=alpha*d;
                if (pre) {
                  let h = beta[u], g0 = dv[u];
                  dh[s+j]+=g0*h;
                  grads.r[r+j]+=g0*H[s+j]*h*(1-h)
                }
              }
              dv[u]+=(1-alpha)*d
            }
          }
          for (let j = 0;j<D;j++) grads.v[r+j]+=dv[m+j]*(1-X[m+j]*X[m+j])
        }
      }
      return loss
    }
    return {run, step, grads, sums, p}
  }

  function shuffle(len, seed, epoch) {
    let R = random((seed+epoch*1000003)>>>0), idx = Array.from({length:len}, (_, i)=>i);
    for (let k = len-1;k>0;k--) {
      let j = Math.floor(R()*(k+1)), x = idx[j];
      idx[j] = idx[k];
      idx[k] = x
    }
    return idx
  }

  function epoch(m, data, seed, e, beg = 0, end = data.length) {
    let idx = shuffle(data.length, seed, e), s = 0, n = 0;
    for (let i = beg;i<end;i++) {
      let [f, y] = data[idx[i]];
      s+=m.run(f, y, true);
      n+=y.length*(width[f]-1)/width[f];
      if ((i+1)%24===0||i===data.length-1) m.step(.145);
    }
    return [s/n, s, n]
  }

  function validate(m, data) {
    let s = 0, n = 0;
    for (let [f, y] of data) {
      s+=m.run(f, y, false);
      n+=y.length*(width[f]-1)/width[f]
    }
    return s/n
  }
  return {D, V, width, length, forms, prepare, init, machine, random, epoch, validate, shuffle}
}

function inspect(L, db, p, mode) {
  const m = L.machine(db, p, mode, false), D = L.D, V = L.V;

  function distribution(h, k = 1, exclude = false) {
    let found = [], heap = [[0, 1]];

    function push(a) {
      if (found.length===k&&a[0]<=found[k-1][0]) return;
      if (a[1]>=V) {
        let idx = a[1]-V;
        if (exclude&&(idx===0||idx===1||db.vocab[idx]==="，"||db.vocab[idx]==="。")) return;
        found.push([a[0], idx]);
        found.sort((x, y)=>y[0]-x[0]);
        if (found.length>k) found.length = k;
      }else heap.push(a)
    }
    while (heap.length) {
      let [u, node] = heap.pop();
      if (found.length===k&&u<=found[k-1][0]) continue;
      let s = p.b[node];
      for (let j = 0;j<D;j++) s+=p.o[node*D+j]*h[j];
      let a = [u-Math.log1p(Math.exp(s)), db.left[node]], b = [u-Math.log1p(Math.exp(-s)), db.right[node]];
      if (s>0) {
        push(a);
        push(b)
      }else {
        push(b);
        push(a)
      }
    }
    return found
  }

  function generate(form, prompt, seed = 33, temp = .85) {
    let w = L.width[form], len = L.length[form], R = L.random(seed), str = [...prompt], y = new Int32Array(len);
    for (let t = 0;t<len;t++) {
      if ((t+1)%w===0) str[t] = Math.floor(t/w)%2?"。":"，";
      else if (t>=str.length) {
        let opts;
        m.run(form, y.subarray(0, t+1), false, (j, h)=> {
          if (t===j) opts = distribution(h, 32, true)
        });
        let prob = opts.map(a=>Math.exp((a[0]-opts[0][0])/temp)), n = R()*prob.reduce((s, z)=>s+z, 0), i = 0;
        while (i<31&&(n-=prob[i])>0) i++;
        str[t] = db.vocab[opts[i][1]]
      }
      y[t] = db.id.get(str[t])??1
    }
    return str.join("")
  }

  function evaluate(split, top1 = true) {
    let data = db.encode(split), rows = [], cols = L.length.map(n=>Array(n).fill(0));
    for (let [f, y] of data) {
      let w = L.width[f], row = [0, 0, 0, 0, 0, 0, 0, 0, 0, f, 0, 0];
      m.run(f, y, false, (j, h, nll)=> {
        row[0]+=nll;
        row[1]++;
        if (top1) row[2]+=+(distribution(h)[0][1]===y[j]);
        if (y[j]!==1) {
          row[3]+=nll;
          row[4]++
        }
        if (j>=w) {
          let i = (y[j]===y[j-w])?5:7;
          row[i]+=nll;
          row[i+1]++
        }
        else {
          row[10]+=nll;
          row[11]++
        }
        cols[f][j]+=nll
      });
      rows.push(row)
    }
    let a = rows.reduce((a, b)=>a.map((v, i)=>v+b[i]), Array(12).fill(0));
    return {rows, cols, stats:{nll:a[0]/a[1], top1:top1?a[2]/a[1]:null, known:a[3]/a[4], covered:a[4], n:a[1], repeated:a[5]/a[6], nr:a[6], other:a[7]/a[8], first:a[10]/a[11]}}
  }
  return {distribution, generate, evaluate, m}
}
module.exports = {lab, inspect};
