"""
A decoder-only Transformer (GPT) language model, written from scratch in PyTorch.

Architecture follows "Attention Is All You Need" (Vaswani et al., 2017),
decoder half only, with the pre-LayerNorm arrangement used by GPT-2.

Shape notation used in comments:
    B = batch size
    T = time / sequence length (number of tokens in context)
    C = embedding size (n_embd)
    nh = number of attention heads (n_head)
    nkv = number of key/value heads (n_kv_head, nh unless grouped-query attention is on)
    H = head size (n_embd // n_head)

Positions are learned absolute embeddings by default, as in the lecture. pos_emb="rope"
swaps them for rotary position embeddings (Su et al., 2021, "RoFormer"), which rotate each
head's queries and keys by an angle that grows with position, so attention scores depend
only on how far apart two tokens are.
"""

import hashlib
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256  # maximum context length
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    # Share one (vocab_size, C) matrix between the token embedding and the output layer.
    # Off by default so checkpoints saved before this option existed load as they were trained.
    tie_weights: bool = False
    # "learned": a (block_size, C) table of position vectors added to the token embeddings.
    # "rope": no table; queries and keys are rotated by position inside every attention layer.
    # "learned" by default so older checkpoints, which don't store this, load as they were trained.
    pos_emb: str = "learned"
    # Key/value heads for grouped-query attention (Ainslie et al., 2023): each key/value head is
    # shared by n_head // n_kv_head query heads, so the key/value projection and the cache shrink
    # by that factor. 1 is multi-query attention (Shazeer, 2019). None means one per query head,
    # plain multi-head attention, which is how every checkpoint before this option was trained.
    n_kv_head: int | None = None

    def __post_init__(self):
        if type(self.vocab_size) is not int or self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be a positive integer, got {self.vocab_size}")
        if type(self.block_size) is not int or self.block_size <= 0:
            raise ValueError(f"block_size must be a positive integer, got {self.block_size}")
        if type(self.n_embd) is not int or self.n_embd <= 0:
            raise ValueError(f"n_embd must be a positive integer, got {self.n_embd}")
        if type(self.n_head) is not int or self.n_head <= 0:
            raise ValueError(f"n_head must be a positive integer, got {self.n_head}")
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if type(self.n_layer) is not int or self.n_layer <= 0:
            raise ValueError(f"n_layer must be a positive integer, got {self.n_layer}")
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)) or not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if not isinstance(self.tie_weights, bool):
            raise TypeError(f"tie_weights must be a boolean, got {type(self.tie_weights).__name__}")
        assert self.pos_emb in POS_EMBS, f"pos_emb must be one of {POS_EMBS}, got {self.pos_emb!r}"
        if self.n_kv_head is not None:
            if type(self.n_kv_head) is not int or self.n_kv_head <= 0:
                raise ValueError(f"n_kv_head must be a positive integer or None, got {self.n_kv_head!r}")
            if self.n_head % self.n_kv_head != 0:
                raise ValueError(f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})")

    @property
    def kv_heads(self) -> int:
        """How many key/value heads attention has: n_kv_head, or n_head when that is None."""
        return self.n_head if self.n_kv_head is None else self.n_kv_head


POS_EMBS = ("learned", "rope")
ROPE_BASE = 10000.0  # the wavelengths of the rotations run from 2*pi to about 2*pi*ROPE_BASE positions


def rope_tables(n_positions: int, head_size: int, base: float = ROPE_BASE):
    """cos and sin of every rotation angle, each (n_positions, H/2).

    Pair i of a head (dimensions 2i and 2i+1) turns at frequency base^(-2i/H) radians per
    position: the first pair a full radian per step, the last pair so slowly that it barely
    moves across the window. Position p turns pair i by p * base^(-2i/H).
    """
    assert head_size % 2 == 0, "rotary embeddings rotate pairs of dimensions, so head_size must be even"
    inv_freq = base ** (-torch.arange(0, head_size, 2, dtype=torch.float32) / head_size)  # (H/2,)
    angles = torch.outer(torch.arange(n_positions, dtype=torch.float32), inv_freq)     # (n_positions, H/2)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate each pair of dimensions (2i, 2i+1) of x (B, nh, T, H) by its angle for that position.

    cos and sin are (T, H/2), one row per position of x. Rotating the query at position m and
    the key at position n multiplies their dot product's pair i by a rotation of (m - n) times
    the pair's frequency, so the score depends on the offset between the two tokens, not on
    where they are. A rotation keeps every pair's length, so the vectors' norms don't change.
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]  # (B, nh, T, H/2) each: the two halves of every pair
    rotated = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)  # (B, nh, T, H/2, 2)
    return rotated.flatten(-2)  # (B, nh, T, H), pairs back in place


def upgrade_state_dict(state_dict: dict, n_head: int, n_layer: int) -> dict:
    """Return a copy of state_dict with old per-head attention weights fused.

    Older checkpoints stored one key/query/value Linear per head
    (blocks.{l}.sa.heads.{h}.{key,query,value}.weight, each (H, C)) plus a
    tril mask per head. The model now keeps them in a single (3C, C) weight,
    blocks.{l}.sa.qkv.weight, laid out as [query; key; value] with the heads
    stacked inside each part. A state dict that is already fused comes back
    unchanged (as a copy).
    """
    sd = dict(state_dict)
    for l in range(n_layer):
        p = f"blocks.{l}.sa."
        if f"{p}heads.0.query.weight" not in sd:
            continue
        parts = []
        for name in ("query", "key", "value"):
            parts += [sd.pop(f"{p}heads.{h}.{name}.weight") for h in range(n_head)]
        sd[f"{p}qkv.weight"] = torch.cat(parts, dim=0)
        for h in range(n_head):
            sd.pop(f"{p}heads.{h}.tril", None)
    return sd


def check_top_p(top_p: float | None):
    """Refuse a top_p outside (0, 1]: 0 would keep no tokens, and above 1 means nothing."""
    if top_p is not None and not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")


def top_p_filter(logits, top_p: float):
    """Nucleus (top-p) filtering: keep the fewest most-likely tokens whose probabilities add up to top_p.

    logits: (B, V). Returns a copy with every other token set to -inf, so a softmax over it
    renormalises over the kept tokens. Unlike top-k, the number kept changes with the step:
    after \"ROMEO\" a confident model may keep one or two characters, at the start of a word
    it may keep twenty. A token is kept if the tokens ranked strictly above it hold less than
    top_p of the probability, so the most likely token is always kept, and the token that
    takes the total past top_p is kept too. Equal probabilities are ranked by the sort.
    """
    check_top_p(top_p)
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)  # (B, V) each
    probs = F.softmax(sorted_logits, dim=-1)                             # (B, V), largest first
    above = probs.cumsum(dim=-1) - probs  # (B, V): mass of the tokens ranked above each one
    drop_sorted = above >= top_p          # the top token has above = 0, so it is never dropped
    drop = torch.zeros_like(drop_sorted).scatter(-1, order, drop_sorted)  # back to vocab order
    return logits.masked_fill(drop, float("-inf"))


class KVCache:
    """Keys and values already computed for the tokens in the context window.

    During generation every step used to run the whole window through the model again,
    even though only the newest token is new. Keys and values for earlier tokens never
    change (a token only attends to itself and the past), so they can be kept and reused:
    each step then costs one position of compute instead of up to block_size.

    Per layer the cache holds k and v of shape (B, nkv, t, H), where t is the number of
    positions in the window so far and nkv the number of key/value heads (nh, or fewer with
    grouped-query attention, which is what makes its cache smaller). With learned absolute
    position embeddings it cannot slide: dropping the oldest token would shift every other
    token's position, and the position is baked into every cached key and value.
    GPT.next_logits handles a full window by starting a new cache instead. With rotary embeddings the keys are cached before they
    are rotated and the values carry no position at all, so the cache can drop its oldest
    position (trim) and keep going, one token at a time.
    """

    def __init__(self, n_layer: int):
        if type(n_layer) is not int or n_layer <= 0:
            raise ValueError(f"n_layer must be a positive integer, got {n_layer}")
        self.k = [None] * n_layer
        self.v = [None] * n_layer
        self.seen = 0  # length of the sequence the cache has been fed, including tokens since dropped

    def __len__(self) -> int:
        """Number of positions cached (the same for every layer between forward passes)."""
        return self.positions(0)

    def positions(self, layer: int) -> int:
        if type(layer) is not int or not 0 <= layer < len(self.k):
            raise IndexError(f"layer {layer} out of range for cache with {len(self.k)} layers")
        return 0 if self.k[layer] is None else self.k[layer].size(2)

    def clear(self):
        """Drop every cached position (seen is left alone)."""
        self.k = [None] * len(self.k)
        self.v = [None] * len(self.v)

    def trim(self, keep: int):
        """Keep only the newest `keep` positions in every layer (the sliding window for rotary models)."""
        self.k = [None if k is None else k[:, :, -keep:] for k in self.k]
        self.v = [None if v is None else v[:, :, -keep:] for v in self.v]

    def update(self, layer: int, k, v):
        """Append this step's k, v (B, nkv, T, H) for one layer and return all of them (B, nkv, t + T, H)."""
        if type(layer) is not int or not 0 <= layer < len(self.k):
            raise IndexError(f"layer {layer} out of range for cache with {len(self.k)} layers")
        if not isinstance(k, torch.Tensor):
            raise TypeError(f"k must be a torch.Tensor, got {type(k).__name__}")
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"v must be a torch.Tensor, got {type(v).__name__}")
        if k.dim() != 4:
            raise ValueError(f"k must be a 4D tensor of shape (B, nkv, T, H), got {k.dim()}D tensor")
        if v.dim() != 4:
            raise ValueError(f"v must be a 4D tensor of shape (B, nkv, T, H), got {v.dim()}D tensor")
        if k.shape != v.shape:
            raise ValueError(f"k shape {tuple(k.shape)} does not match v shape {tuple(v.shape)}")
        if k.dtype != v.dtype:
            raise TypeError(f"k dtype {k.dtype} does not match v dtype {v.dtype}")
        if k.device != v.device:
            raise ValueError(f"k device {k.device} does not match v device {v.device}")
        if self.k[layer] is not None:
            prev_k = self.k[layer]
            if k.shape[0] != prev_k.shape[0] or k.shape[1] != prev_k.shape[1] or k.shape[3] != prev_k.shape[3]:
                raise ValueError(
                    f"k shape {tuple(k.shape)} incompatible with cached shape {tuple(prev_k.shape)}"
                )
            if k.dtype != prev_k.dtype:
                raise TypeError(f"k dtype {k.dtype} does not match cached dtype {prev_k.dtype}")
            if k.device != prev_k.device:
                raise ValueError(f"k device {k.device} does not match cached device {prev_k.device}")
            k = torch.cat((self.k[layer], k), dim=2)
            v = torch.cat((self.v[layer], v), dim=2)
        self.k[layer], self.v[layer] = k, v
        return k, v


class MultiHeadAttention(nn.Module):
    """Causal (masked) self-attention with all heads computed together.

    One Linear produces the queries, keys and values for every head at once,
    then the heads become an extra batch axis, so the whole layer is a few
    large matrix multiplies instead of a Python loop over heads. Each head
    still attends independently over its own H-wide slice.

    With grouped-query attention (config.n_kv_head < n_head) there are fewer key/value heads
    than query heads: query head h reads key/value head h // (nh // nkv), so neighbouring
    query heads share one. Each query head still has its own queries, scores and softmax; only
    the keys they score and the values they read are shared. With n_kv_head = n_head (the
    default) this is exactly ordinary multi-head attention, with the same weights.
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.kv_heads
        self.head_size = config.n_embd // config.n_head
        self.kv_size = self.n_kv_head * self.head_size  # nkv * H, C when every query head has its own
        # Rows [0:C) are queries, then kv_size rows of keys, then kv_size rows of values; query
        # head h owns rows h*H:(h+1)*H of the queries, key/value head g rows g*H:(g+1)*H of each.
        # Without grouping that is [query; key; value] with C rows each, the (3C, C) of before.
        self.qkv = nn.Linear(config.n_embd, config.n_embd + 2 * self.kv_size, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        # Lower-triangular mask: token t may only look at tokens 0..t.
        # A buffer so it moves with the model, but not saved: it is rebuilt from block_size.
        self.register_buffer(
            "tril", torch.tril(torch.ones(config.block_size, config.block_size)), persistent=False
        )
        self.rope = config.pos_emb == "rope"
        if self.rope:
            # Rotation tables for window positions 0..block_size-1, each (block_size, H/2).
            # Not saved: like the mask, they follow from the config.
            cos, sin = rope_tables(config.block_size, self.head_size)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x, cache: KVCache | None = None, layer: int = 0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split([C, self.kv_size, self.kv_size], dim=2)  # (B, T, C), (B, T, nkv*H) x2
        # Split into heads and move the head axis next to the batch axis.
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)     # (B, nh, T, H)   what each token is looking for
        k = k.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)  # (B, nkv, T, H)  what each token contains
        v = v.view(B, T, self.n_kv_head, self.head_size).transpose(1, 2)  # (B, nkv, T, H)  what each token shares

        # With a cache, the T new tokens sit at positions P..P+T-1 after P cached ones,
        # and attend to the cached keys and values as well as their own.
        P = 0
        if cache is not None:
            P = cache.positions(layer)
            k, v = cache.update(layer, k, v)  # each (B, nkv, P + T, H): only the shared heads are cached

        if self.rope:
            # Rotate by position in the window: the new queries sit at P..P+T-1, the keys at
            # 0..P+T-1. The cache keeps keys unrotated, so after it drops its oldest position
            # every key is simply rotated for its new place. Only offsets between positions
            # matter, so this gives the same scores as rotating by position in the whole text.
            q = apply_rope(q, self.rope_cos[P:P + T], self.rope_sin[P:P + T])  # (B, nh, T, H)
            k = apply_rope(k, self.rope_cos[:P + T], self.rope_sin[:P + T])    # (B, nkv, P + T, H)

        if self.n_kv_head != self.n_head:
            # Give every query head its group's keys and values: head h gets kv head h // group.
            # repeat_interleave copies each kv head group times in a row, [kv0, kv0, kv1, kv1, ...].
            group = self.n_head // self.n_kv_head
            k = k.repeat_interleave(group, dim=1)  # (B, nh, P + T, H)
            v = v.repeat_interleave(group, dim=1)  # (B, nh, P + T, H)

        # Attention scores for every head at once.
        # Scaled by 1/sqrt(head_size) so softmax does not saturate at init.
        wei = q @ k.transpose(-2, -1) * self.head_size**-0.5  # (B, nh, T, P + T)
        # Rows P..P+T-1 of the mask: new token i sees positions 0..P+i. Without a cache P = 0.
        wei = wei.masked_fill(self.tril[P:P + T, :P + T] == 0, float("-inf"))  # no peeking at the future
        wei = F.softmax(wei, dim=-1)
        wei = self.attn_dropout(wei)

        out = wei @ v  # (B, nh, T, H)  weighted sum of values (over P + T positions)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # concatenate the heads
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """Per-token MLP: lets each token 'think' about what it gathered from attention."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.ReLU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (MLP)."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.sa = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffwd = FeedForward(config)

    def forward(self, x, cache: KVCache | None = None, layer: int = 0):
        # Residual connections: x + f(x) keeps a clean gradient path through deep stacks.
        x = x + self.sa(self.ln1(x), cache, layer)
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        if config.pos_emb == "learned":
            self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        if config.tie_weights:
            # Weight tying (Press & Wolf, 2017): the embedding maps token -> vector with row
            # token_embedding_table.weight[i], and the output layer scores vector -> token i with
            # the dot product against row i of lm_head.weight. Both are (vocab_size, C), so one
            # matrix can do both jobs: a token's input vector is also the direction that predicts
            # it. That saves vocab_size * C parameters, and every row gets a gradient on every
            # step through the output layer, not only when its token appears in the input.
            # The output bias (vocab_size,) stays separate.
            self.lm_head.weight = self.token_embedding_table.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load weights, converting checkpoints saved with the old per-head attention layout."""
        state_dict = upgrade_state_dict(state_dict, self.config.n_head, self.config.n_layer)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def num_params(self) -> int:
        # parameters() lists a shared tensor once, so a tied matrix is only counted once
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, cache: KVCache | None = None):
        """Logits (B, T, vocab_size) for idx (B, T), and the loss if targets are given.

        With a cache, idx holds only tokens the cache has not seen yet. They are placed
        after the cached positions, and their keys and values are added to the cache.
        """
        if not isinstance(idx, torch.Tensor):
            raise TypeError(f"idx must be a torch.Tensor, got {type(idx).__name__}")
        if idx.dim() != 2:
            raise ValueError(f"idx must be a 2D tensor of shape (B, T), got {idx.dim()}D tensor")
        if idx.size(1) == 0:
            raise ValueError("idx sequence length must be at least 1, got 0")
        if idx.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            raise TypeError(f"idx must be an integer tensor, got {idx.dtype}")

        if targets is not None:
            if not isinstance(targets, torch.Tensor):
                raise TypeError(f"targets must be a torch.Tensor, got {type(targets).__name__}")
            if targets.dim() != 2:
                raise ValueError(f"targets must be a 2D tensor of shape (B, T), got {targets.dim()}D tensor")
            if targets.shape != idx.shape:
                raise ValueError(f"targets shape {tuple(targets.shape)} does not match idx shape {tuple(idx.shape)}")
            if targets.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
                raise TypeError(f"targets must be an integer tensor, got {targets.dtype}")

        B, T = idx.shape
        P = len(cache) if cache is not None else 0  # positions already in the cache
        assert P + T <= self.config.block_size, f"sequence length {P + T} exceeds block_size {self.config.block_size}"
        x = self.token_embedding_table(idx)  # (B, T, C)
        if self.config.pos_emb == "learned":
            x = x + self.position_embedding_table(torch.arange(P, P + T, device=idx.device))  # + (T, C)
        # (with rotary embeddings, positions are applied to queries and keys inside attention)
        for l, block in enumerate(self.blocks):
            x = block(x, cache, l)  # (B, T, C)
        x = self.ln_f(x)        # (B, T, C)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T).to(torch.long))
        return logits, loss

    @torch.no_grad()
    def next_logits(self, idx, cache: KVCache):
        """Logits (B, vocab_size) for the token after idx (B, T), reusing cached keys and values.

        Call it once per new token with the whole sequence so far: the first call fills the
        cache from the last block_size tokens, later calls feed only idx's newest token.
        When the window is full there is no free position for the next token. With learned
        positions the cache is rebuilt from the most recent half of the window, so the model
        sees between block_size/2 and block_size tokens, the same rule the browser engine
        (web/engine.js) uses; rebuilding costs one forward pass over block_size/2 tokens, once
        every block_size/2 tokens. With rotary positions the cache slides instead: the oldest
        position is dropped and the new token goes in after the other block_size - 1, so every
        prediction sees a full window and no step costs more than one token.

        A sliding cache is not the same as rerunning the last block_size tokens from scratch.
        In layers after the first, a cached key or value was computed when its token could
        still see tokens that have since left the window, so some of their information stays
        in the cache. evaluate.py --kv-cache measures what that does to the loss.
        """
        block, keep = self.config.block_size, self.config.block_size // 2
        if len(cache) == 0:
            new = idx[:, -block:]  # first call: everything that fits
        else:
            assert idx.size(1) == cache.seen + 1, "next_logits expects exactly one new token per call"
            if len(cache) >= block and self.config.pos_emb == "rope":
                cache.trim(block - 1)  # no room left: drop the oldest position and slide
                new = idx[:, -1:]
            elif len(cache) >= block:
                cache.clear()      # no room left: start over on the recent half
                new = idx[:, -keep:]
            else:
                new = idx[:, -1:]  # (B, 1)
        logits, _ = self(new, cache=cache)
        cache.seen = idx.size(1)
        return logits[:, -1, :]

    @staticmethod
    def _sample(logits, temperature: float, top_k: int | None, top_p: float | None = None):
        """Draw one token per row from logits (B, vocab_size), returning (B, 1).

        A temperature of 0 selects the token with the highest logit directly (argmax).
        For positive temperature, temperature scales the logits first, then top-k and top-p
        remove unlikely tokens (top-p is measured on what top-k left, renormalised), and
        the rest are sampled.
        """
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            raise TypeError(f"temperature must be a float or integer, got {type(temperature).__name__}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        check_top_p(top_p)
        if temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)  # (B, 1)
        logits = logits / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float("-inf")
        if top_p is not None:
            logits = top_p_filter(logits, top_p)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)  # (B, 1)

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                 use_cache: bool = False, top_p: float | None = None):
        """Autoregressively sample max_new_tokens tokens, extending idx of shape (B, T).

        Without the cache every step reruns the last block_size tokens, so the context is
        always as long as it can be. With use_cache=True each step only computes the newest
        token; the results are the same until the window fills, after which the context
        drops back to half the window, or with rotary positions the cache slides (see
        next_logits). That is much faster for long samples, but not token-for-token identical
        past the first window.

        temperature=0 selects the token with the highest logit (greedy argmax decoding).

        top_p (nucleus sampling) keeps, at each step, only the most likely tokens whose
        probabilities add up to top_p; see top_p_filter. None or 1.0 keeps every token.
        """
        if not isinstance(idx, torch.Tensor):
            raise TypeError(f"idx must be a torch.Tensor, got {type(idx).__name__}")
        if idx.dim() != 2:
            raise ValueError(f"idx must be a 2D tensor of shape (B, T), got {idx.dim()}D tensor")
        if idx.size(1) == 0:
            raise ValueError("idx context cannot be empty (sequence length must be at least 1)")
        if idx.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
            raise TypeError(f"idx must be an integer tensor, got {idx.dtype}")
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            raise TypeError(f"temperature must be a float or integer, got {type(temperature).__name__}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        check_top_p(top_p)
        if top_p is not None and top_p >= 1.0:
            top_p = None  # keep everything, and skip the sort so the samples match top_p=None exactly
        cache = KVCache(self.config.n_layer) if use_cache else None
        for _ in range(max_new_tokens):
            if use_cache:
                logits = self.next_logits(idx, cache)
            else:
                idx_cond = idx[:, -self.config.block_size:]  # crop to the context window
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :]                    # only the last time step matters
            idx_next = self._sample(logits, temperature, top_k, top_p)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def _paired_generator(seed: int, *key) -> torch.Generator:
    """A CPU generator seeded from the run's seed and a name, the same in every process.

    Python's hash() changes between runs, so the name goes through SHA-256 instead.
    """
    digest = hashlib.sha256("/".join(str(part) for part in (seed, *key)).encode("utf-8")).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") & (2**63 - 1))


def paired_init_(model: GPT, seed: int) -> GPT:
    """Re-draw the starting weights so they depend on each weight's name, not on the model's shape.

    The ordinary init draws every weight from one random stream in the order the modules were
    built. A grouped-query model's attention projection has fewer rows, so it takes fewer numbers
    from that stream, and every weight built after it starts differently from the baseline's
    even with the same seed. Here each weight matrix gets its own generator, seeded by
    (seed, parameter name), so two models of different shapes share every weight they have in
    common: the embeddings, the feed-forward layers, the output layer and, in attention, the
    output projection and every query head.

    The fused (C + 2 x nkv x H, C) projection is drawn one head at a time, with a generator per
    (name, part, head). Query head h is always drawn as head h. Key/value head g, shared by query
    heads g*group .. (g+1)*group - 1, is drawn as the baseline's head g*group, the first query
    head of its group: with 1 key/value head it gets head 0's keys and values, with 2 the keys
    and values of heads 0 and 2. So grouping keeps some of the baseline's key/value heads and
    drops the rest, and nothing else about the starting point changes.

    The distribution is the one _init_weights uses, normal(0, 0.02) for Linear and Embedding
    weights; biases stay at zero and LayerNorm at ones and zeros, which need no random numbers.
    A tied output layer is the embedding's tensor, so it is drawn once, as the embedding.
    Changes the model in place and returns it.
    """
    std = 0.02
    seen = set()
    with torch.no_grad():
        for module_name, module in model.named_modules():
            if not isinstance(module, (nn.Linear, nn.Embedding)) or id(module.weight) in seen:
                continue
            seen.add(id(module.weight))
            name = f"{module_name}.weight"
            w = module.weight
            if isinstance(module, nn.Linear) and module_name.endswith(".sa.qkv"):
                attn = model.blocks[int(module_name.split(".")[1])].sa
                H, nh, nkv = attn.head_size, attn.n_head, attn.n_kv_head
                group = nh // nkv
                C = nh * H
                rows = []
                for h in range(nh):  # (H, C) each, rows [0:C) of the projection
                    rows.append(torch.empty(H, w.shape[1]).normal_(0.0, std, generator=_paired_generator(seed, name, "query", h)))
                for part in ("key", "value"):  # (H, C) each, nkv heads after the queries
                    for g in range(nkv):
                        rows.append(torch.empty(H, w.shape[1]).normal_(
                            0.0, std, generator=_paired_generator(seed, name, part, g * group)))
                full = torch.cat(rows)  # (C + 2 x nkv x H, C)
                assert full.shape == w.shape and C == model.config.n_embd
                w.copy_(full)
            else:
                w.copy_(torch.empty(w.shape).normal_(0.0, std, generator=_paired_generator(seed, name)))
    return model
