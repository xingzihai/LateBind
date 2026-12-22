const {lab, inspect} = require("./model.cjs");
const fs = require("node:fs"), raw = JSON.parse(fs.readFileSync(process.argv[2] || require("node:path").join(__dirname, "../../../LateBind-Poetry-V4/corpus.json"), "utf8")), data = {}, L = lab();
for (let key of ["train", "val", "test"]) data[key] = L.forms.map(f=>raw[key][f]);
let db = L.prepare(data), train = db.encode("train"), val = db.encode("val");
if (train.length!==32404||val.length!==1694) throw Error("Check corpus version");
const set = (process.argv[3]||"11").split(",").map(Number), modes = (process.argv[4]||"lanes").split(",");
const prefix = ["山中一夜雨", "春风又绿江南岸", "明月松间照", "故乡今夜思千里"];
if (!set.every(Number.isSafeInteger)) throw Error("Integer seeds required");
for (let seed of set) for (let mode of modes) {
  if (fs.existsSync("tiny-"+seed+"-"+mode+".json")||fs.existsSync("tiny-"+seed+"-"+mode+"-weights.json")) throw Error("Use an empty output directory");
  if (!["local", "lanes", "offset", "att", "read", "near"].includes(mode)) throw Error(mode);
  let m = L.machine(db, L.init(db, seed, mode), mode), best = Infinity, model = null, log = [];
  for (let e = 1;e<=5;e++) {
    let start = Date.now(), [loss, _, n] = L.epoch(m, train, seed, e), ms = Date.now()-start;
    let score = L.validate(m, val);
    console.log(seed, mode, e, loss, score);
    if (n!==1230924) throw Error("Check data");
    log.push({e, train:loss, val:score, ms, chars:n});
    if (score<best) {
      best = score;
      model = structuredClone(m.p)
    }
  }
  const agent = inspect(L, db, model, mode), result = agent.evaluate("test");
  const examples = prefix.map((s, f)=>agent.generate(f, s)), key = "tiny-"+seed+"-"+mode;
  console.log(result.stats, examples);
  fs.writeFileSync(key+".json", JSON.stringify({mode, seed, log, result, examples}));
  fs.writeFileSync(key+"-weights.json", JSON.stringify({mode, vocab:db.vocab, left:db.left, right:db.right, p:Object.fromEntries(Object.entries(model).map(([k, v])=>[k, [...v]]))}));
}
