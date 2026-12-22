function qa() {
  const train = [
  ['L', '甲在乙里', '甲放在乙', '甲装进乙里', '把甲放进乙', '甲进了乙', '甲移到乙里', '甲被放进了乙', '甲放到乙中', '甲换到乙', '把甲转交给乙', '甲交给乙', '甲去了乙', '甲运到乙了', '甲现在在乙'], 
  ['R', '乙里面有甲', '乙里装着甲', '乙带着甲', '乙拿着甲', '乙保管甲', '乙收下了甲', '乙中放了甲', '乙载着甲', '乙带上甲'], 
  ['C', '甲记下乙的位置', '甲记录了乙的去向', '甲抄下乙的地址', '甲保存乙当时的地点', '甲写下了乙在哪里', '甲记的是乙的所在地'], 
  ['S', '交换甲和乙的记录', '甲跟乙互换记录', '甲和乙的地址交换', '调换甲与乙的位置记录', '甲乙两条记录对换'], 
  ['Q', '甲现在在哪里', '甲的位置在哪', '去哪儿能找到甲', '甲记的是什么', '甲上写的哪里', '甲的记录是什么', '甲现在在哪儿', '甲去了哪里', '哪里能找到甲'], 
  ['N', '甲比乙新', '甲和乙颜色相同', '甲跟乙一样重', '甲靠近乙', '甲和乙有同样的标签', '甲与乙形状相似']
  ];
  const novel = [['甲已经放在乙里面', '把甲改放进乙中', '甲后来去了乙', '甲的位置改为乙', '甲已运抵乙', '把甲挪到了乙'], ['乙里面装着甲', '乙现在带着甲', '乙收好了甲', '乙的内部放着甲'], ['甲刚记下了乙的位置', '甲抄录了乙当时的地址', '甲上写下乙的所在地', '甲注明乙所处的地方'], ['交换甲与乙两条记录', '甲和乙互换各自的记录', '将甲和乙的记录对调'], ['如今甲在哪里', '甲的位置究竟在哪儿', '甲上记下的地点是哪里', '甲最后去了哪儿'], ['甲和乙大小相同', '甲要比乙重', '甲与乙的颜色相近']];

  function random(s) {
    return n=> {
      s = (Math.imul(s, 1664525)+1013904223)>>>0;
      return Math.floor(s/4294967296*n)
    }
  }

  function features(s) {
    s = '^'+s+'$';
    let out = [];
    for (let i = 0;i<s.length;i++) for (let j = 1;j<=3&&i+j<=s.length;j++) out.push(s.slice(i, i+j));
    return out
  }
  const W = new Map(), cache = new Map(), samples = [];
  for (let [k, ...a] of train) for (let s of a) samples.push([k==='R'?s.replace(/[甲乙]/g, x=>x==='甲'?'乙':'甲'):s, k]);

  function infer(s, kind) {
    let z = new Float64Array(6), u = features(s);
    for (let f of u) {
      if (!W.has(f)&&kind) W.set(f, new Float64Array(6));
      let w = W.get(f);
      if (w) for (let j = 0;j<6;j++) z[j]+=w[j]
    }
    let norm = 0;
    for (let j = 0;j<6;j++) norm+=z[j] = Math.exp(z[j]);
    let best = 0;
    for (let j = 0;j<6;j++) {
      if (z[j]>z[best]) best = j
    }
    if (kind) for (let f of u) for (let j = 0;j<6;j++) W.get(f)[j]+=.08*((train[j][0]===kind?1:0)-z[j]/norm);
    return [train[best][0], Array.from(z, x=>x/norm)]
  }
  const rng = random(31);
  for (let epoch = 0;epoch<60;epoch++) {
    for (let j = samples.length-1;j>0;j--) {
      let i = rng(j+1);
      [samples[i], samples[j]] = [samples[j], samples[i]]
    }
    for (let [s, k] of samples) infer(s, k)
  }

  function parse(s) {
    let entities = [];
    let pat = s.replace(/「([^」]+)」/g, (_, x)=>'甲乙'[entities.push(x)-1]);
    if (!cache.has(pat)) cache.set(pat, infer(pat));
    let [op, prob] = cache.get(pat);
    return [op, entities[0], entities[1], prob]
  }

  function execute(seq, mode) {
    const cur = new Map(), out = [];

    function read(x) {
      let seen = new Set();
      while (cur.has(x)) {
        if (seen.has(x)) return '循环';
        seen.add(x);
        x = cur.get(x)
      }
      return x
    }
    for (let [kind, a, b] of seq) {
      if (kind==='R') {
        [a, b] = [b, a];
        kind = 'L'
      }
      if (kind==='Q') out.push(read(a));
      else if (kind==='L') cur.set(a, mode==='snapshot'?read(b):b);
      else if (kind==='C'&&mode!=='nocopy') cur.set(a, read(b));
      else if (kind==='S') {
        let x = cur.get(a), y = cur.get(b);
        cur.set(a, y);
        cur.set(b, x)
      }
    }
    return out
  }
  // Independent event-log baseline, evaluated against the same parsed sentences.
  function linear(seq) {
    const log = [], out = [];

    function look(a, i = log.length-1) {
      let seen = new Set();
      while (true) {
        if (seen.has(a)) return '循环';
        seen.add(a);
        let j = i;
        while (j>=0&&log[j][0]!==a) j--;
        if (j<0) return a;
        a = log[j][1]
      }
    }
    for (let [k, a, b] of seq) {
      if (k==='Q') out.push(look(a));
      if (k==='L') log.push([a, b]);
      if (k==='R') log.push([b, a]);
      if (k==='C') log.push([a, look(b)]);
      if (k==='S') {
        let latest = u=>log.findLast(item=>item[0]===u)?.[1];
        let x = latest(a), y = latest(b);
        log.push([a, y], [b, x])
      }
    }
    return out
  }
  const eq = (a, b)=>JSON.stringify(a)===JSON.stringify(b);

  function run(seed, n, held) {
    let r = random(seed), wrong = {}, stat = {}, first = [], addr = 0, op = 0, tot = 0, nll = 0, mismatch = 0;
    for (let i = 0;i<n;i++) {
      const depth = [1, 2, 4, 8, 16][i%5], sent = [], gold = [], key = '钥匙'+(r(900)+100), base = '箱'+r(900), c = j=>base+'号'+j;
      const cities = ['南京', '贵阳', '青岛', '昆明', '杭州', '厦门', '重庆', '上海', '长春', '长沙', '银川', '西安'];

      function city() {
        return cities.splice(r(cities.length), 1)[0]
      }
      const a = city(), b = city(), d = city(), e = city(), note = '甲纸', other = '乙纸', change = !!r(2), swap = !!r(2);

      function emit(k, x, y) {
        let j = train.findIndex(a=>a[0]===k), arr = held?novel[j]:train[j].slice(1);
        let t = arr[r(arr.length)];
        gold.push([k, x, y]);
        if (t.indexOf('乙')>=0&&t.indexOf('乙')<t.indexOf('甲'))[x, y] = [y, x];
        sent.push(t.replace(/[甲乙]/g, ch=>'「'+(ch==='甲'?x:y)+'」'))
      }

      function link(x, y) {
        if (r(2)) emit('L', x, y);
        else emit('R', y, x)
      }
      link(c(depth-1), a);
      for (let h = depth-2;h>=0;h--) link(c(h), c(h+1));
      link(key, c(0));
      emit('C', note, key);
      for (let u = 0;u<3;u++) emit('N', key, '物品'+r(99));
      if (change) {
        link('包', d);
        link(key, '包')
      }
      link(c(depth-1), b);
      link('信封', e);
      emit('C', other, '信封');
      if (swap) emit('S', note, other);
      for (let x of [key, note, other]) emit('Q', x);
      const answers = [change?d:b, swap?e:a, swap?a:e], pred = sent.map(parse);
      if (!eq(execute(gold, 'full'), answers)||!eq(linear(gold), answers)) throw Error('gold');
      for (let j = 0;j<pred.length;j++) {
        let [k, x, y] = gold[j], [kk, xx, yy, prob] = pred[j];
        let want = k==='R'?[y, x]:[x, y], got = kk==='R'?[yy, xx]:[xx, yy];
        tot++;
        if (k===kk) op++;
        if (eq(got, want)) addr++;
        nll-=Math.log(prob[train.findIndex(t=>t[0]===k)]);
        if (k!==kk) wrong[k+'>'+kk] = (wrong[k+'>'+kk]||0)+1
      }
      for (let mode of ['full', 'log', 'snapshot', 'nocopy', 'gold_snapshot', 'gold_nocopy']) {
        let got = mode==='log'?linear(pred):execute(mode.startsWith('gold')?gold:pred, mode.replace('gold_', ''));
        if (mode==='log'&&!eq(got, execute(pred, 'full'))) mismatch++;
        if (mode==='full'&&!eq(got, answers)&&first.length<1) first.push([sent.join('。'), answers, got]);
        for (let z of ['all', 'd'+depth, depth>=4?'long':'short']) {
          let cnt = stat[z+mode]??= [0, 0, 0];
          cnt[0]++;
          cnt[1]+=+eq(got, answers);
          for (let j = 0;j<3;j++) cnt[2]+=+(got[j]===answers[j])
        }
      }
    }
    return {seed, tot, op, addr, nll, mismatch, wrong, stat, first}
  }

  function ask(text) {
    const sentences = text.split(/[，。！？；,.!?;\n]+/u).map(t=>t.trim()).filter(Boolean);
    const events = [], answers = [];
    for (const s of sentences) {
      const [op, x, y, probs] = parse(s);
      if (!x||(op!=='Q'&&!y)||Math.max(...probs)<.5) {
        answers.push('没看懂这句，'+s);
        continue
      }
      events.push([op, x, y]);
      if (op==='Q') {
        let value = execute(events, 'full').at(-1);
        if (value==null||value===x) answers.push('还不能确定'+x+'的位置。');
        else if (value==='循环') answers.push('关于'+x+'的线索形成了循环。');
        else answers.push(x+'对应的地点或容器是'+value+'。')
      }
    }
    return answers.join('\n')||'请用「名字」在哪里来提问。'
  }
  return {ask, run, size:samples.length}
}
module.exports = qa;
if (require.main===module) {
  const engine = qa();
  for (const seed of [101, 211, 307, 401, 503]) console.log(JSON.stringify(engine.run(seed, 1000, true)))
}
