// Proposed architecture only. Runtime and activations depend on the future implementation.
const cfg = require('../next.json');
const {vocab, width: d, layers, ff, models, heads, batch_tokens} = cfg;
const assert = require('node:assert/strict');
const perBlock = 4*d*d + 3*d*ff + 2*d;
const total = vocab*d + layers*perBlock + d;
assert.equal(total, 6951168);
assert.equal(d % heads, 0);
const variants = {};
for (const [name, lags] of Object.entries(models)) {
  const attention = name === 'attention';
  if (!attention) assert.equal(d % lags.length, 0);
  // Actual cache may differ. These counts exclude weights, prefill and work buffers.
  const elems = attention ? 2*d*cfg.context : d/lags.length * lags.reduce((a,b)=>a+b,0);
  variants[name] = { parameters: total, historyBytesBF16: 2*layers*elems };
}
const updates = [cfg.pilot_tokens, cfg.confirm_tokens].map(tokens => {
  assert.equal(tokens % batch_tokens, 0);
  return tokens/batch_tokens;
});
console.log(JSON.stringify({perBlock, variants, pilotSteps: updates[0], confirmSteps: updates[1]},null,2));
