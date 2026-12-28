// Browser inference engine for the GPT checkpoint. Plain JS, no dependencies.
// Mirrors model.py: token + position embeddings, n_layer pre-LN blocks of causal
// multi-head attention and a ReLU MLP, final LayerNorm and linear head.
// Uses a key/value cache so each new token costs one position of compute.
// Positions are either a learned table added to the token embeddings, or rotary
// embeddings (config.pos_emb === 'rope') that rotate each head's queries and keys.
// With grouped-query attention (config.n_kv_head < n_head) there are fewer key/value
// heads than query heads, and query head h reads key/value head h / (n_head / n_kv_head),
// rounded down, as in model.py; the cache then holds only the shared heads.
//
// The tokenizer comes from web/tokenizer.js and is built from the state the export
// stores in the blob, so the same engine runs character-level and BPE checkpoints.
// In the page, tokenizer.js is inlined before this file; in Node it is required.
const tokenizerLib = typeof createTokenizer === 'function'
  ? { createTokenizer }
  : require('./tokenizer.js');

function halfToFloat(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

function decodeTensor(t) {
  const bin = typeof atob === 'function' ? atob(t.b64) : Buffer.from(t.b64, 'base64').toString('binary');
  const n = bin.length / 2, out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = halfToFloat(bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8));
  return out;
}

// Nucleus (top-p) filtering, the same rule as top_p_filter in model.py.
// p: probabilities (V), which may be unnormalised (they are divided by their sum here).
// Returns a Uint8Array (V) with 1 for every token kept: a token is kept if the tokens
// ranked strictly above it hold less than topP of the probability, so the most likely
// token is always kept, and so is the one that takes the total past topP. topP >= 1
// keeps everything. Equal probabilities are ranked by id, lowest first.
function nucleusMask(p, topP) {
  const V = p.length, keep = new Uint8Array(V);
  if (!(topP > 0 && topP <= 1)) throw new Error(`top-p must be in (0, 1], got ${topP}`);
  if (topP >= 1) return keep.fill(1);
  let sum = 0; for (let i = 0; i < V; i++) sum += p[i];
  const order = Array.from(p.keys()).sort((a, b) => p[b] - p[a] || a - b);
  let above = 0;  // mass of the tokens ranked above the current one
  for (const i of order) {
    if (above >= topP * sum) break;
    keep[i] = 1;
    above += p[i];
  }
  return keep;
}

const ROPE_BASE = 10000;  // the same base as model.py's ROPE_BASE

function createGPT(blob) {
  const cfg = blob.config, C = cfg.n_embd, NH = cfg.n_head, HS = C / NH, L = cfg.n_layer, V = cfg.vocab_size;
  const block = cfg.block_size;
  // Key/value heads. Exports of ordinary models leave n_kv_head out (as they did before it
  // existed), which means one per query head.
  const NKV = cfg.n_kv_head == null ? NH : cfg.n_kv_head;
  if (!Number.isInteger(NKV) || NKV <= 0 || NH % NKV !== 0) {
    throw new Error(`n_kv_head must be a positive divisor of n_head (${NH}), got ${cfg.n_kv_head}`);
  }
  const GROUP = NH / NKV;   // query heads per key/value head
  const KV = NKV * HS;      // width of the keys (and of the values) for one token
  // Exports of learned-position models leave pos_emb out, as they did before it existed.
  const posType = cfg.pos_emb || 'learned';
  if (posType !== 'learned' && posType !== 'rope') throw new Error(`unknown position embeddings: ${posType}`);
  const rope = posType === 'rope';
  const W = {};
  for (const k in blob.tensors) W[k] = decodeTensor(blob.tensors[k]);
  // Exports from before BPE support stored only the character list.
  const tokState = blob.tokenizer || { type: 'char', chars: blob.chars };
  const tok = tokenizerLib.createTokenizer(tokState);
  if (tok.vocabSize !== V) throw new Error(`tokenizer has ${tok.vocabSize} tokens but the model expects ${V}`);

  // y = W x + b, W stored row-major (out, in) like nn.Linear
  function linear(x, w, b, nOut, nIn, y) {
    for (let o = 0; o < nOut; o++) {
      let s = b ? b[o] : 0; const row = o * nIn;
      for (let i = 0; i < nIn; i++) s += w[row + i] * x[i];
      y[o] = s;
    }
    return y;
  }
  function layerNorm(x, g, b, y) {
    let mean = 0; for (let i = 0; i < C; i++) mean += x[i]; mean /= C;
    let v = 0; for (let i = 0; i < C; i++) { const d = x[i] - mean; v += d * d; } v /= C;
    const inv = 1 / Math.sqrt(v + 1e-5);
    for (let i = 0; i < C; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
    return y;
  }

  // Attention q/k/v for every head as one (C + 2KV, C) weight: rows [0, C) are queries,
  // [C, C + KV) keys, [C + KV, C + 2KV) values. Query head h owns rows h*HS..(h+1)*HS of
  // the queries, key/value head g rows g*HS..(g+1)*HS of the keys and of the values.
  // Without grouping KV = C and this is the (3C, C) [query; key; value] of before.
  // Older exports stored one key/query/value matrix per head; stack those the same way
  // (they come from before grouped-query attention, so they always have NKV = NH).
  function fusedQKV(p) {
    if (W[p + 'sa.qkv.weight']) {
      const w = W[p + 'sa.qkv.weight'];
      if (w.length !== (C + 2 * KV) * C) {
        throw new Error(`${p}sa.qkv.weight has ${w.length / C} rows, expected ${C + 2 * KV} for ${NKV} key/value heads`);
      }
      return w;
    }
    if (NKV !== NH) throw new Error('per-head attention weights can only be read without grouped-query attention');
    const w = new Float32Array(3 * C * C);
    ['query', 'key', 'value'].forEach((name, part) => {
      for (let hd = 0; hd < NH; hd++) w.set(W[`${p}sa.heads.${hd}.${name}.weight`], (part * C + hd * HS) * C);
    });
    return w;
  }

  // pre-pack per-layer weights
  const layers = [];
  for (let l = 0; l < L; l++) {
    const p = `blocks.${l}.`;
    layers.push({
      ln1g: W[p + 'ln1.weight'], ln1b: W[p + 'ln1.bias'], qkvW: fusedQKV(p),
      projW: W[p + 'sa.proj.weight'], projB: W[p + 'sa.proj.bias'],
      ln2g: W[p + 'ln2.weight'], ln2b: W[p + 'ln2.bias'],
      f1W: W[p + 'ffwd.net.0.weight'], f1B: W[p + 'ffwd.net.0.bias'],
      f2W: W[p + 'ffwd.net.2.weight'], f2B: W[p + 'ffwd.net.2.bias'],
    });
  }
  const tokEmb = W['token_embedding_table.weight'], posEmb = W['position_embedding_table.weight'];
  const lnfG = W['ln_f.weight'], lnfB = W['ln_f.bias'], headB = W['lm_head.bias'];
  // A model trained with tied weights scores tokens with its embedding matrix (V x C), so the
  // export leaves lm_head.weight out rather than ship the same matrix twice.
  const headW = W['lm_head.weight'] || tokEmb;

  // scratch buffers
  const x = new Float32Array(C), h = new Float32Array(C), cat = new Float32Array(C), tmp = new Float32Array(C);
  const qkv = new Float32Array(C + 2 * KV), ff = new Float32Array(4 * C), logits = new Float32Array(V);
  const scale = 1 / Math.sqrt(HS);

  // Rotary position embeddings, as in model.py's rope_tables and apply_rope: pair i of a
  // head (dimensions 2i and 2i+1) is turned by p * ROPE_BASE^(-2i/HS) radians at position p.
  // model.py caches keys unrotated and turns every cached key for its place in the window
  // on each step. Here each query and key is turned once, by its position p in the whole
  // text, and the key is cached already turned. A query at p meets a key at p - d with
  // angles that differ by d times the pair's frequency either way, so the scores are the
  // same, and sliding the window is just dropping the oldest key and value.
  const invFreq = new Float64Array(HS / 2);
  for (let i = 0; i < HS / 2; i++) invFreq[i] = Math.pow(ROPE_BASE, -2 * i / HS);
  const ropeCos = new Float64Array(HS / 2), ropeSin = new Float64Array(HS / 2);
  function ropeAngles(p) {  // fill ropeCos and ropeSin (HS/2) for position p
    for (let i = 0; i < HS / 2; i++) { const a = p * invFreq[i]; ropeCos[i] = Math.cos(a); ropeSin[i] = Math.sin(a); }
  }
  function rotate(v) {  // turn each pair of v (HS) in place by the angles ropeAngles() set
    for (let i = 0; i < HS / 2; i++) {
      const a = v[2 * i], b = v[2 * i + 1], c = ropeCos[i], s = ropeSin[i];
      v[2 * i] = a * c - b * s;
      v[2 * i + 1] = a * s + b * c;
    }
  }

  // cacheK[l][g] and cacheV[l][g] hold one HS-wide vector per position in the window, for
  // each of the NKV key/value heads g (NH of them without grouping).
  // pos counts the tokens fed since reset(): with learned positions it is also the window
  // position of the next token, with rotary ones it keeps growing as the window slides.
  let cacheK, cacheV, pos, lastAtt = new Float32Array(0);
  function reset() {
    cacheK = layers.map(() => Array.from({ length: NKV }, () => []));
    cacheV = layers.map(() => Array.from({ length: NKV }, () => []));
    pos = 0;
  }
  reset();

  // Feed one token at the next position, return logits for what follows it.
  // With rotary positions a full window slides: the oldest position is dropped first,
  // so the new token sees the block - 1 before it (model.py's next_logits does the same).
  // With learned positions there is no row of the table past the window, so callers
  // have to reset() and prime again before it fills (session() re-primes on half).
  function step(token) {
    if (rope) {
      if (cacheK[0][0].length >= block) {
        for (let l = 0; l < L; l++) for (let g = 0; g < NKV; g++) { cacheK[l][g].shift(); cacheV[l][g].shift(); }
      }
      ropeAngles(pos);
      for (let i = 0; i < C; i++) x[i] = tokEmb[token * C + i];
    } else {
      if (pos >= block) throw new Error(`position ${pos} is past the ${block}-token window`);
      for (let i = 0; i < C; i++) x[i] = tokEmb[token * C + i] + posEmb[pos * C + i];
    }
    const attAcc = new Float32Array(cacheK[0][0].length + 1);  // one weight per position in the window
    for (let l = 0; l < L; l++) {
      const ly = layers[l];
      layerNorm(x, ly.ln1g, ly.ln1b, h);
      linear(h, ly.qkvW, null, C + 2 * KV, C, qkv);  // queries, keys and values for all heads at once
      // Cache this token's key and value for each key/value head first, so the query heads
      // that share a head all score the same keys and read the same values.
      for (let g = 0; g < NKV; g++) {
        const k = qkv.slice(C + g * HS, C + (g + 1) * HS);   // copied: kept in the cache
        const v = qkv.slice(C + KV + g * HS, C + KV + (g + 1) * HS);
        if (rope) rotate(k);                                 // values carry no position
        cacheK[l][g].push(k); cacheV[l][g].push(v);
      }
      for (let hd = 0; hd < NH; hd++) {
        const off = hd * HS;
        const q = qkv.subarray(off, off + HS);
        if (rope) rotate(q);
        const g = Math.floor(hd / GROUP);                    // the key/value head this query head reads
        const Ks = cacheK[l][g], Vs = cacheV[l][g];
        const T = Ks.length, att = new Float32Array(T);
        let mx = -Infinity;
        for (let t = 0; t < T; t++) {
          let s = 0; const kt = Ks[t];
          for (let i = 0; i < HS; i++) s += q[i] * kt[i];
          att[t] = s * scale; if (att[t] > mx) mx = att[t];
        }
        let sum = 0; for (let t = 0; t < T; t++) { att[t] = Math.exp(att[t] - mx); sum += att[t]; }
        for (let i = 0; i < HS; i++) cat[off + i] = 0;
        for (let t = 0; t < T; t++) {
          const a = att[t] / sum, vt = Vs[t];
          attAcc[t] += a / (L * NH);
          for (let i = 0; i < HS; i++) cat[off + i] += a * vt[i];
        }
      }
      linear(cat, ly.projW, ly.projB, C, C, tmp);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
      layerNorm(x, ly.ln2g, ly.ln2b, h);
      linear(h, ly.f1W, ly.f1B, 4 * C, C, ff);
      for (let i = 0; i < 4 * C; i++) if (ff[i] < 0) ff[i] = 0;
      linear(ff, ly.f2W, ly.f2B, C, 4 * C, tmp);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
    }
    pos++;
    lastAtt = attAcc;
    layerNorm(x, lnfG, lnfB, h);
    return linear(h, headW, headB, V, C, logits);
  }

  // run a whole context from position 0, return logits after its last token
  function prime(ids) {
    reset();
    let out = null;
    for (const t of ids) out = step(t);
    return out;
  }

  // Temperature first, then top-k, then top-p measured on what top-k left (like
  // GPT._sample in model.py), then one draw. With topP = 1 the filter is skipped and
  // rand() is called exactly once, so seeded samples are the same as before top-p existed.
  function sample(lg, temperature, topK, rand, topP = 1) {
    const p = new Float32Array(V);
    let mx = -Infinity;
    for (let i = 0; i < V; i++) { p[i] = lg[i] / temperature; if (p[i] > mx) mx = p[i]; }
    if (topK && topK < V) {
      const cut = Array.from(p).sort((a, b) => b - a)[topK - 1];
      for (let i = 0; i < V; i++) if (p[i] < cut) p[i] = -Infinity;
    }
    for (let i = 0; i < V; i++) p[i] = Math.exp(p[i] - mx);  // unnormalised probabilities
    if (topP < 1) { const keep = nucleusMask(p, topP); for (let i = 0; i < V; i++) if (!keep[i]) p[i] = 0; }
    let sum = 0; for (let i = 0; i < V; i++) sum += p[i];
    let r = rand() * sum;
    for (let i = 0; i < V; i++) { r -= p[i]; if (r <= 0) return i; }
    return V - 1;
  }

  // Next-token probabilities at this temperature. With topP < 1 the tokens outside the
  // nucleus get 0 and the rest are renormalised, so these are the odds pick() draws from.
  function softmax(lg, temperature, topP = 1) {
    const p = new Float32Array(V); let mx = -Infinity;
    for (let i = 0; i < V; i++) { p[i] = lg[i] / temperature; if (p[i] > mx) mx = p[i]; }
    for (let i = 0; i < V; i++) p[i] = Math.exp(p[i] - mx);
    if (topP < 1) { const keep = nucleusMask(p, topP); for (let i = 0; i < V; i++) if (!keep[i]) p[i] = 0; }
    let sum = 0; for (let i = 0; i < V; i++) sum += p[i];
    for (let i = 0; i < V; i++) p[i] /= sum;
    return p;
  }

  // An empty prompt starts from a newline, like sample.py. For the character model this
  // is id 0, as before; for BPE, id 0 is the byte 0x00, which training never saw.
  const START = (() => { try { const ids = tok.encode('\n'); return ids.length ? ids : [0]; } catch (e) { return [0]; } })();

  // A writing session. Only one session is live at a time (they share the key/value cache).
  // When the context window fills, a learned-position model re-primes on the most recent
  // half of the window, so it always sees between block/2 and block tokens. A rotary model
  // slides instead (see step), so after the first block tokens it always sees a full window.
  function session(promptIds) {
    const keep = Math.floor(block / 2);
    let ctx = promptIds.length ? promptIds.slice(-block) : START.slice();
    let lg = Float32Array.from(prime(ctx)), att = lastAtt;
    return {
      probs: (temperature = 1.0, topP = 1) => softmax(lg, temperature, topP),
      attention: () => ({ ids: ctx.slice(), weights: att }),
      pick: (temperature = 1.0, topK = 0, rand = Math.random, topP = 1) => sample(lg, temperature, topK, rand, topP),
      push(t) {
        ctx.push(t);
        if (rope) { if (ctx.length > block) ctx = ctx.slice(-block); lg = Float32Array.from(step(t)); }
        else if (pos >= block) { ctx = ctx.slice(-keep); lg = Float32Array.from(prime(ctx)); }
        else lg = Float32Array.from(step(t));
        att = lastAtt;
      },
    };
  }

  // Streaming generator. When the context window fills, it re-primes on the most recent
  // half of the window (learned positions) or slides one token along (rotary), as session() does.
  function generator(promptIds, { temperature = 1.0, topK = 0, rand = Math.random, topP = 1 } = {}) {
    const s = session(promptIds);
    return { next() { const t = s.pick(temperature, topK, rand, topP); s.push(t); return t; } };
  }

  // The character tokenizer throws on characters it never saw; the page drops them
  // instead (and warns about them with unknown()). BPE can encode any text.
  const unknown = s => tok.unknown(s);
  const encode = s => {
    const bad = new Set(unknown(s));
    return tok.encode(bad.size ? Array.from(s).filter(c => !bad.has(c)).join('') : s);
  };

  return {
    config: cfg, step: blob.step, valLoss: blob.val_loss,
    kvHeads: NKV,                              // key/value heads per layer (n_head unless grouped)
    positions: posType,                        // 'learned' or 'rope'
    tokenizer: tokState.type,                  // 'char' or 'bpe'
    chars: tokState.type === 'char' ? tokState.chars : null,
    encode, unknown,
    decode: ids => tok.decode(ids),
    piece: id => tok.piece(id),                // text of one token, for labels
    decoder: () => tok.decoder(),              // turns ids into text as they are written
    prime: ids => Float32Array.from(prime(ids)),
    generator, session,
  };
}

if (typeof module !== 'undefined') module.exports = { createGPT, nucleusMask };
