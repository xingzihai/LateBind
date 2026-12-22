function writePoem(model, opening, form = 0, seed = 33, temperature = .85) {
  const {mode, p, vocab, left, right} = model;
  if (mode!=='read') throw Error('请使用 read 模型权重');
  if (![0, 1, 2, 3].includes(form)||!Number.isInteger(seed)||!(temperature>0)) throw Error('体裁、种子或温度错误');
  const id = new Map(vocab.map((c, i)=>[c, i])), w = 6+2*(form%2), n = w*(form<2?4:8), lag = [1, 2, w-1, 2*w-1];
  const banks = lag.map(s=>new Float32Array(s*4)), v = new Float32Array(16), score = new Float64Array(8192);
  let chars = [...opening.replace(/[，。！、？,.!?\s]/gu, '')];
  if (chars.length>=w) throw Error('请只输入首行，最多 '+(w-1)+' 字');
  let prev = 0;
  for (let t = 0;t<n;t++) {
    for (let j = 0;j<16;j++) {
      const group = j>>2, bank = banks[group], at = 4*(t%lag[group])+(j%4);
      const u = prev*16+j, old = bank[at], x = Math.fround(Math.tanh(p.v[u]));
      const a = Math.fround(1/(1+Math.exp(-p.g[u]))), b = Math.fround(1/(1+Math.exp(-p.r[u])));
      v[j] = x+b*old+p.p[16*t+j]+p.p[(64+form)*16+j];
      bank[at] = a*old+(1-a)*x
    }
    if ((t+1)%w===0) chars[t] = (Math.floor(t/w)%2?'。':'，');
    else if (t>=chars.length) {
      for (let i = 1;i<4096;i++) {
        let z = p.b[i];
        for (let j = 0;j<16;j++) z+=v[j]*p.o[16*i+j];
        score[left[i]] = score[i]-Math.log1p(Math.exp(z));
        score[right[i]] = score[i]-Math.log1p(Math.exp(-z))
      }
      const ids = Array.from({length:4094}, (_, j)=>j+2).filter(i=>!['，', '。'].includes(vocab[i]));
      ids.sort((a, b)=>score[4096+b]-score[4096+a]);
      const mass = ids.slice(0, 32).map(i=>Math.exp((score[4096+i]-score[4096+ids[0]])/temperature));
      seed = (Math.imul(seed, 1664525)+1013904223)>>>0;
      let u = seed/4294967296*mass.reduce((a, b)=>a+b), i = 0;
      while (i<31&&(u-=mass[i])>0) i++;
      chars[t] = vocab[ids[i]]
    }
    prev = id.get(chars[t])??1
  }
  return chars.join('')
}
const fs = require('node:fs'), [file, start = '山中一夜雨', form = 0, seed = 33, temp = .85] = process.argv.slice(2);
console.log(writePoem(JSON.parse(fs.readFileSync(file, 'utf8')), start, +form, +seed, +temp).replaceAll('。', '。\n').trim())
