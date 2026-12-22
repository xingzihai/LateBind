function paired(results, mode, ref, seeds = [11, 23, 47, 71, 89]) {
  const a = seeds.map(s=>results[s][mode].result.rows), b = seeds.map(s=>results[s][ref].result.rows);
  let N = a[0].length, g = new Float64Array(N), h = new Float64Array(N), w = new Float64Array(N), bySeed = [], byForm = [0, 0, 0, 0], formN = [0, 0, 0, 0], equal = 0;
  for (let j = 0;j<seeds.length;j++) {
    let sum = 0, count = 0, hits = 0;
    for (let i = 0;i<N;i++) {
      let x = a[j][i], y = b[j][i];
      if (x[1]!==y[1]||x[9]!==y[9]) throw Error("Unpaired");
      let z = x[0]-y[0];
      sum+=z;
      count+=x[1];
      hits+=x[2]-y[2];
      g[i]+=z/seeds.length;
      h[i]+=(x[2]-y[2])/seeds.length;
      w[i] = x[1];
      equal+=z/w[i]/(N*seeds.length);
      byForm[x[9]]+=z;
      formN[x[9]]+=w[i]
    }
    bySeed.push([sum/count, hits/count])
  }
  let rng = 81231, boot = [], btop = [];
  for (let r = 0;r<2000;r++) {
    let value = 0, den = 0, hit = 0;
    for (let l = 0;l<N;l++) {
      rng = (Math.imul(1664525, rng)+1013904223)>>>0;
      let i = Math.floor(rng/4294967296*N);
      value+=g[i];
      den+=w[i];
      hit+=h[i]
    }
    boot.push(value/den);
    btop.push(hit/den)
  }

  function ci(v) {
    v.sort((a, b)=>a-b);
    return [v[49], v[1949]]
  }
  return {mode, ref, bySeed, loss:bySeed.reduce((s, y)=>s+y[0], 0)/seeds.length, ci:ci(boot), top:bySeed.reduce((s, y)=>s+y[1], 0)/seeds.length, topCI:ci(btop), equal, form:byForm.map((x, j)=>x/formN[j])}
}
module.exports = paired;
if (require.main===module) {
  const fs = require("node:fs"), ids = [11, 23, 47, 71, 89], d = {};
  for (let i of ids) {
    d[i] = {};
    for (let m of ['att', 'lanes', 'local', 'offset', 'read', 'near']) {
      const path = "tiny-"+i+"-"+m+".json";
      if (fs.existsSync(path)) d[i][m] = JSON.parse(fs.readFileSync(path, "utf8"))
    }
  }
  for (let [a, b] of [["lanes", "att"], ["lanes", "local"], ["lanes", "offset"], ["read", "att"], ["read", "lanes"], ["read", "near"], ["near", "att"]]) {
    let used = ids.filter(i=>d[i][a]&&d[i][b]);
    if (used.length) console.log(paired(d, a, b, used))
  }
}
