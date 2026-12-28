// Test helper: node run_engine.js weights.json '[[ids...], ...]' ['["text", ...]'] ['[[ids...], ...]']
// Prints JSON: the engine's logits after the last token of each id sequence, the ids
// the engine's encode() gives for each text, the ids a session starts from when the
// prompt is empty, and the text each id sequence decodes to through the stream decoder.
// For each sequence in the optional fourth argument, a session starts on its first id
// and is pushed the rest one at a time; sessionProbs holds its next-token
// probabilities after every token, through any re-priming (or sliding) when the window
// fills, and sessionWindows what its attention view shows after every token: the number of
// ids in the window, the number of weights, their sum, and the last id. kvHeads is the
// number of key/value heads the engine built the cache for.
const fs = require('fs');
const path = require('path');
const { createGPT } = require(path.join(__dirname, '..', 'web', 'engine.js'));

const blob = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const seqs = JSON.parse(process.argv[3]);
const texts = JSON.parse(process.argv[4] || '[]');
const streams = JSON.parse(process.argv[5] || '[]');
const gpt = createGPT(blob);
const streamed = ids => { const d = gpt.decoder(); return ids.map(i => d.push(i)).join(''); };
const windowOf = s => {
  const { ids, weights } = s.attention();
  return [ids.length, weights.length, weights.reduce((a, b) => a + b, 0), ids[ids.length - 1]];
};
const sessionRun = ids => {
  const s = gpt.session(ids.slice(0, 1)), probs = [Array.from(s.probs())], windows = [windowOf(s)];
  for (const t of ids.slice(1)) { s.push(t); probs.push(Array.from(s.probs())); windows.push(windowOf(s)); }
  return { probs, windows };
};
const runs = streams.map(sessionRun);
console.log(JSON.stringify({
  logits: seqs.map(ids => Array.from(gpt.prime(ids))),
  encoded: texts.map(s => gpt.encode(s)),
  start: gpt.session([]).attention().ids,
  streamed: seqs.map(streamed),
  tokenizer: gpt.tokenizer,
  sessionProbs: runs.map(r => r.probs),
  sessionWindows: runs.map(r => r.windows),
  positions: gpt.positions,
  kvHeads: gpt.kvHeads,
}));
