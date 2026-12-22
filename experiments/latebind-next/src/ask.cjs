const qa = require('./qa.cjs');
console.log(qa().ask(process.argv.slice(2).join(" ")));
