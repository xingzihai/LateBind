// Run from any directory. No training output or network needed.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {lab} = require('../src/model.cjs');
const probe = require('./gradient.cjs');
const raw = JSON.parse(fs.readFileSync(path.join(__dirname,'../../../LateBind-Poetry-V4/corpus.json'),'utf8'));
const data = {};
for (const k of ['train','val','test']) data[k] = lab().forms.map(f=>raw[k][f]);
assert.deepEqual(Object.values(data).map(groups=>groups.flat().length),[32404,1694,1743]);
const train = new Set(data.train.flat());
assert.ok(!data.test.flat().some(p => train.has(p)));
const algebra = require('../src/algebra.cjs')();
assert.equal(algebra.bad,0);
assert.equal(algebra.components,500004);
console.log('algebra',algebra);

for (const mode of ['local','lanes','offset','att','read','near']) {
  const r = probe(data,mode);
  assert.ok(r.err < 1e-7 && r.n>100,mode);
  assert.equal(r.causal,0);
  assert.equal(r.params,['read','near','att'].includes(mode)?267328:201792);
  console.log(mode, r.n, 'gradient max error',r.err);
}
const engine = require('../src/qa.cjs')();
const rows = [101,211,307,401,503].map(seed=>engine.run(seed,1000,true));
assert.ok(rows.every(r=>r.mismatch===0));
const total = name=>rows.reduce((sum,r)=>sum+r.stat[name][1],0);
assert.equal(total('allfull'),2353);
assert.equal(total('longfull'),1068);
assert.equal(total('alllog'),2353);
assert.equal(total('allsnapshot'),1120);
assert.equal(total('allnocopy'),0);
const reply = engine.ask('「钥匙」在「盒子」里。「盒子」去了「南京」。「便条」记下「钥匙」的位置。「盒子」去了「杭州」。「钥匙」现在在哪里？「便条」记的是什么？');
assert.match(reply,/杭州.*\n.*南京/);
console.log('QA',total('allfull'),'/ 5000');
const {bench}=require('../src/bench.cjs');
for(const Q of [1,8]){
  const b=bench({N:8,T:128,Q,K:2,seed:17,n:2,warm:1,ms:1});
  assert.ok(b.err<1e-9);
}
const fixtures=require('./modern.json');
assert.equal(new Set(fixtures.map(c=>c.id)).size,fixtures.length);
assert.ok(fixtures.every(c=>c.story && c.qa.length && c.qa.every(t=>t.length===2&&t.every(Boolean))));
console.log('OK. Modern Chinese fixtures checked for structure only.');
