# GPT from Scratch

A small GPT language model built from first principles in PyTorch and trained on Shakespeare's plays. It writes new scenes one character at a time, and it runs live in the browser, where you can watch which characters it is weighing up and which earlier characters it is paying attention to.

**[Try the live demo](https://raiyaan-eight.vercel.app/gpt/)**

Built by following Andrej Karpathy's YouTube lecture [Let's build GPT: from scratch, in code, spelled out](https://youtu.be/kCc8FmEb1nY), then extended with a JavaScript port of the model and an interactive browser demo.

![The browser demo writing a scene, with the model's next-character guesses on the right](assets/demo.png)

## Highlights

- **Every Transformer component written by hand:** attention heads, causal mask, multi-head attention, feed-forward layers, residual connections and LayerNorm. No `nn.Transformer`, no pretrained weights.
- **Trained from scratch** on the 1.1M-character Tiny Shakespeare dataset. The small model (0.81M parameters) trains in about 12 minutes on a laptop CPU.
- **Runs in the browser:** the forward pass is ported to plain JavaScript, with a key/value cache. Its outputs match PyTorch to within 0.000003.
- **Shows its thinking:** the demo shows live next-character probabilities, an attention map over the last 64 characters (the window slides along with the text, thanks to rotary position embeddings), and a step mode where you pick the next character yourself.

## Results

| Model | Parameters | Validation loss | Bits/char (full split) | Hardware | Training time |
|---|---|---|---|---|---|
| Random guessing | 0 | 4.17 | 6.022 | | |
| Bigram baseline (`bigram.py`) | 4,225 | 2.49 | 3.591 | CPU | ~10 s |
| GPT, `small` config, learned positions (`checkpoints/ckpt.pt`) | 816,705 | 1.60 | 2.327 | 2-core CPU | 10 min |
| **GPT, `small` config, rotary positions, warmup + cosine, weight decay 0.2 (`checkpoints/rope.pt`, the main model)** | **808,513** | **1.54** | **2.222** | 2-core CPU | 12 min |
| GPT, `full` config | 10.8M | ~1.48 (lecture result) | | GPU | ~30-60 min on a Colab T4 |

Loss is cross-entropy over the 65-character vocabulary (lower is better), estimated from random validation batches at the saved step. Bits per character scores every character of the validation split exactly once (`evaluate.py` for the GPT checkpoints, `bigram.py` for the bigram), so those numbers are exact and on one scale. A bigram is a 65 x 65 table, so the best one can also be counted straight from the training text instead of trained: with add-one smoothing it scores 3.581 bits per character, so 3,000 steps of training get within 0.010 of it, and everything the main model gains over a bigram (1.36 bits per character) comes from looking further back than one character. Without smoothing the counted table gives 187 validation characters probability 0 (23 character pairs, such as `Aj` or `rz`, that never occur in the training 90%), and an infinite loss. The bigram runs are in [`results/bigram_eval.txt`](results/bigram_eval.txt). On the whole validation split the two GPT checkpoints score 2.327 and 2.222 bits per character, and 2.272 against 2.162 when the text is read the way the demo writes it (see [Rotary position embeddings](#rotary-position-embeddings)). The rotary model is the one `sample.py`, `app.py` and the browser demo use; the learned-position model is kept as the baseline most of the comparisons below were measured against. The training logs are in [`results/train_log.txt`](results/train_log.txt) and [`results/train_log_rope_wd02_main.txt`](results/train_log_rope_wd02_main.txt).

### Characters vs byte-pair encoding

Loss per token can't be compared across tokenizers, because a BPE token is about two characters. `evaluate.py` scores every token of the validation split once and reports **bits per character**, which can. Both models use the `small` config and 5,000 training steps on a 2-core CPU; they differ only in the tokenizer.

| Tokenizer | Vocab | Parameters | Chars/token (val) | Context | Loss/token | **Bits/char** |
|---|---|---|---|---|---|---|
| Characters | 65 | 816,705 | 1.00 | 64 chars | 1.613 | **2.327** |
| BPE (`--tokenizer bpe`) | 512 | 931,584 | 1.88 | ~120 chars | 2.834 | **2.177** |

The BPE model needs 6.4% fewer bits per character. Part of that comes from seeing about twice as much text in its 64-token window, and it also has 14% more parameters (its embedding and output layers are bigger). Its training log is in [`results/train_log_bpe.txt`](results/train_log_bpe.txt).

### Learning-rate schedule

`train.py --lr-schedule cosine` warms the learning rate up over the first 100 steps and then lowers it along a cosine curve to a tenth of its peak by the last step. Three runs of the `small` config with the current code, 5,000 steps each on a 2-core CPU, scored with `evaluate.py` on the full validation split:

| Run | Learning rate | Grad clip | Loss/token | **Bits/char** | Training time |
|---|---|---|---|---|---|
| Constant (the default) | 1e-3 every step | off | 1.6225 | **2.341** | 12.0 min |
| Warmup + cosine decay | 1e-5 -> 1e-3 -> 1e-4 | off | 1.5756 | **2.273** | 11.7 min |
| Warmup + cosine decay, clipped | 1e-5 -> 1e-3 -> 1e-4 | 1.0 | 1.5755 | **2.273** | 11.7 min |

The schedule takes 2.9% off the bits per character for the same number of steps and no extra compute (2.0% averaged over four seeds; see [Seed-to-seed spread](#seed-to-seed-spread)). Clipping the gradient norm to 1.0 made no measurable difference here: the average norm before clipping stayed between 0.96 and 1.14 for the whole run, and the losses track the unclipped run closely at every eval. The cosine run's training log is in [`results/train_log_cosine.txt`](results/train_log_cosine.txt). (The learned-position checkpoint, `checkpoints/ckpt.pt`, scores 2.327 with a constant rate; it was trained before the attention heads were batched, which changed the random starting weights, so the constant run above is the like-for-like baseline.)

### Weight tying

`train.py --tie-weights` makes the token embedding and the output layer share one matrix (both are vocab x 128), as GPT-2 does. I trained each tokenizer with and without it, same seed and settings, 5,000 steps on a 2-core CPU, scored with `evaluate.py` on the full validation split:

| Tokenizer, schedule | Weights | Parameters | Loss/token | **Bits/char** |
|---|---|---|---|---|
| Characters, warmup + cosine | separate | 816,705 | 1.576 | **2.273** |
| Characters, warmup + cosine | tied | 808,385 | 1.582 | **2.283** |
| BPE (512), constant | separate | 931,584 | 2.834 | **2.177** |
| BPE (512), constant | tied | 866,048 | 2.842 | **2.184** |

At this size tying doesn't help: it removes 1% of the character model's parameters and 7% of the BPE model's, and both end up 0.3-0.4% worse in bits per character, with train loss higher too, so the shared matrix costs a little capacity rather than reducing overfitting. These are single runs, and a gap of 0.01 bits is about one seed-to-seed standard deviation (see below), so tying is no better and possibly no worse. The training logs are [`results/train_log_tied.txt`](results/train_log_tied.txt) and [`results/train_log_bpe_tied.txt`](results/train_log_bpe_tied.txt). The defaults stay untied.

Those runs used learned positions, so once the main model became the rotary one trained with warmup + cosine decay (see [below](#rotary-position-embeddings)), I checked tying again on that recipe, over the same two seeds as the untied runs and scored the same three ways (`seeds.py --kv-cache`, the two seeds side by side with one thread each, 19.5 minutes):

| Seed | Weights | Parameters | Default | `--stride 1` | `--kv-cache` |
|---|---|---|---|---|---|
| 1337 | separate | 808,513 | 2.237 | 2.178 | 2.179 |
| 1337 | tied | 800,193 | 2.233 | 2.174 | 2.175 |
| 1 | separate | 808,513 | 2.236 | 2.173 | 2.173 |
| 1 | tied | 800,193 | 2.251 | 2.191 | 2.191 |
| Mean | tied - separate | -8,320 | +0.006 | +0.007 | +0.007 |

Same answer: tying was 0.004 bits per character better on seed 1337 and 0.015-0.018 worse on seed 1, so on average it is a little worse, by less than one seed-to-seed standard deviation. The browser engine runs tied rotary checkpoints too, but there's no reason to swap the main model. Everything is in [`results/rope_tied_eval.txt`](results/rope_tied_eval.txt).

### Weight decay

AdamW shrinks every weight a little each step (by `lr x weight_decay`), separately from the gradient. Until now `train.py` used PyTorch's default: 0.01 on every parameter, LayerNorm gains and biases included. `train.py --weight-decay 0.1` puts the parameters in two groups instead, the way GPT-2 and nanoGPT do: the weight matrices and embedding tables (803,072 parameters) are decayed by 0.1, and the biases and LayerNorm gains and shifts (5,441) aren't decayed at all, since pulling a LayerNorm gain towards 0 works against the normalisation instead of regularising anything. I trained the main recipe (rotary, warmup + cosine) with it on the same two seeds as before, side by side with one thread each (19.5 minutes):

| Seed | Weight decay | Default | `--stride 1` | `--kv-cache` |
|---|---|---|---|---|
| 1337 | 0.01 on everything | 2.237 | 2.178 | 2.179 |
| 1337 | 0.1 on matrices only | 2.225 | 2.162 | 2.163 |
| 1 | 0.01 on everything | 2.236 | 2.173 | 2.173 |
| 1 | 0.1 on matrices only | 2.231 | 2.170 | 2.171 |
| Mean | new - old | -0.009 | -0.010 | -0.009 |

It was better on both seeds and all three ways of scoring, by 0.012-0.016 bits per character on seed 1337 and 0.002-0.005 on seed 1. The average gain of about 0.009 is still a little under one seed-to-seed standard deviation, so it is a small, consistent improvement rather than a proven one. The weight matrices of the seed-1337 model end up 12% smaller in L2 norm than the main checkpoint of the time, the same recipe and seed without it (40.5 against 46.2), and its LayerNorm gains, no longer pulled towards 0, average 1.046 instead of 1.003. Train loss went down slightly as well as validation loss, so the gap between them barely moved (0.203 against 0.209 nats on seed 1337). The default stays as it was, so every committed checkpoint and earlier result is reproducible. Everything, including both training logs, is in [`results/rope_wd_eval.txt`](results/rope_wd_eval.txt).

That run changed two things at once, the amount of decay and which parameters get it, so I split them on seed 1337, where the full change helped most. `--weight-decay 0.01` keeps the old amount with the new split, and the new `--decay-all` flag keeps the old split with a new amount (`--weight-decay 0.1 --decay-all` decays all 808,513 parameters by 0.1; `--weight-decay 0.01 --decay-all` is exactly the default optimizer). Both ran side by side with one thread each (16.5 minutes):

| Seed 1337 | Default | `--stride 1` | `--kv-cache` |
|---|---|---|---|
| 0.01 on everything (the default) | 2.237 | 2.178 | 2.179 |
| 0.01 on matrices only | 2.236 | 2.175 | 2.176 |
| 0.1 on everything | 2.232 | 2.171 | 2.172 |
| 0.1 on matrices only | 2.225 | 2.162 | 2.163 |

Leaving biases and LayerNorm out at the old amount did almost nothing (0.001-0.003). Raising the amount on everything did about a third of the full gain (0.005-0.007), and both together did the most (0.012-0.016). The weights show why the two go together: at 0.1 on everything the LayerNorm gains are pulled down to an average of 0.829 (against 1.046 with them left alone and 1.003 at the default), so the stronger decay also works against the normalisation, while at 0.01 it is too weak on the gains for leaving them out to matter. This is one seed, and every gap in the table is under the seed-to-seed spread, so it's a reading, not a result. The logs and weight statistics are in [`results/rope_wd_split_eval.txt`](results/rope_wd_split_eval.txt).

The second seed didn't back that reading up. I ran the same two halves on seed 1 (19.6 minutes each, side by side):

| Weight decay | Seed 1 | Mean of both seeds | Mean, `--kv-cache` |
|---|---|---|---|
| 0.01 on everything (the default) | 2.236 | 2.237 | 2.176 |
| 0.01 on matrices only | 2.250 | 2.243 | 2.184 |
| 0.1 on everything | 2.232 | 2.232 | 2.170 |
| 0.1 on matrices only | 2.231 | 2.228 | 2.167 |

On seed 1 the amount did all the work: 0.1 on everything was as good as 0.1 on matrices only, even with its LayerNorm gains squashed to the same 0.830. And 0.01 on matrices only came out 0.014-0.018 *worse* than the default, though all it changes is not decaying 5,441 parameters at a tiny rate, which says more about how noisy one run is than about weight decay. Over the two seeds, raising the amount is what helps (0.005-0.006 bits per character), and leaving biases and LayerNorm out adds only 0.003-0.004 at 0.1, inside the noise.

Since the amount is what matters, I tried more of it: `--weight-decay 0.2` on matrices only, both seeds trained at once with `seeds.py --jobs 2` (16.6 minutes for the pair):

| Weight decay, matrices only | Seed 1337 | Seed 1 | Mean | Mean, `--stride 1` | Mean, `--kv-cache` |
|---|---|---|---|---|---|
| 0.01 on everything (the default) | 2.237 | 2.236 | 2.237 | 2.176 | 2.176 |
| 0.1 | 2.225 | 2.231 | 2.228 | 2.166 | 2.167 |
| 0.2 | 2.222 | 2.226 | 2.224 | 2.163 | 2.164 |

0.2 is the best so far on both seeds and all three scores, 0.012-0.013 bits per character better than the default on average, but only 0.003-0.004 better than 0.1, so the gain is flattening out and that last step is well inside the noise. The weight matrices end up at an L2 norm of 35.5 (against 46.2 for the main checkpoint of the time), and the two seeds landed unusually close (2.163 and 2.165 through the cache). Logs are in [`results/rope_wd02_eval.txt`](results/rope_wd02_eval.txt).

A 0.012 gain over two seeds is about one seed-to-seed standard deviation of the learned model, not enough to retrain the main checkpoint on, so I added a third seed (2) for both the default and 0.2, side by side with one thread each (17 minutes for the pair). Both runs start from the same weights and batches, so I compared them seed by seed with the new `seeds.py --baseline`, which pairs runs with the baseline's run of the same seed:

| Seed | Default | 0.2 on matrices only | Difference | Through the cache: default | 0.2 | Difference |
|---|---|---|---|---|---|---|
| 1337 | 2.237 | 2.222 | -0.015 | 2.179 | 2.163 | -0.016 |
| 1 | 2.236 | 2.226 | -0.010 | 2.173 | 2.165 | -0.008 |
| 2 | 2.234 | 2.219 | -0.015 | 2.175 | 2.160 | -0.015 |
| Mean | 2.236 | 2.222 | -0.013 | 2.176 | 2.163 | -0.013 |

0.2 is better on all three seeds and all three scores (`--stride 1` too: -0.013 on average), by 0.013 bits per character with a standard error of 0.002-0.003, so 5-8 standard errors from zero. The default recipe's own seed-to-seed std over these three seeds is only 0.002-0.003, much tighter than the 0.009-0.010 of the learned model below, so the gain is several times the noise. That settles it: weight decay 0.2 on matrices only earns a new main checkpoint. Seed 2 and the paired tables are at the end of [`results/rope_wd02_eval.txt`](results/rope_wd02_eval.txt).

So `checkpoints/rope.pt` is now that model: seed 1337, retrained on both cores with `--weight-decay 0.2` added to the rotary cosine recipe (11.9 minutes). It scored 2.222 bits per character (loss 1.5405, the same as the one-thread run in the table) and 2.162 through the cache, against 2.237 and 2.178 for the model it replaced, and its matrices and LayerNorm gains match the sweep's (L2 norm 35.5, mean gain 1.065). The browser demo was rebuilt from it. Its log, the scores of the old and new main models and a sample are in [`results/train_log_rope_wd02_main.txt`](results/train_log_rope_wd02_main.txt).

### Grouped-query attention

Until now every query head had its own keys and values. Grouped-query attention (`train.py --n-kv-head N`, from Ainslie et al., 2023, and used in the largest Llama 2 model and in Llama 3) keeps all 4 query heads but gives the layer only N key/value heads, each shared by 4 / N neighbouring query heads; `--n-kv-head 1` is multi-query attention (Shazeer, 2019), one set of keys and values for every head. Each query head still has its own queries, scores and softmax, so the heads can still look for different things, but the heads in a group score the same keys and read the same values. The point is the key/value cache: it holds N heads instead of 4, so a full 64-character window takes 64 KiB with 1 head instead of 256 (and 768 KiB instead of 4.6 MB for the `full` architecture), and the key and value rows of the attention projection shrink with it. I trained the main recipe with 2 and with 1 key/value head on the same three seeds as its baseline, side by side with one thread each:

| Key/value heads | Parameters | Seed 1337 | Seed 1 | Seed 2 | Through the cache: seed 1337 | Seed 1 | Seed 2 | Mean | Against the baseline |
|---|---|---|---|---|---|---|---|---|---|
| 4, one per query head (the baseline) | 808,513 | 2.222 | 2.226 | 2.219 | 2.163 | 2.165 | 2.160 | 2.163 | |
| 2 | 742,977 | 2.238 | 2.245 | 2.206 | 2.180 | 2.187 | 2.143 | 2.170 | +0.017, +0.022, -0.017 |
| 1 (multi-query) | 710,209 | 2.227 | 2.233 | 2.237 | 2.166 | 2.172 | 2.177 | 2.172 | +0.003, +0.007, +0.017 |

`--stride 1` lands within 0.001 of the cache column on every run. Multi-query attention is worse than the baseline on all three seeds and all three scores, by 0.003-0.018 bits per character (0.009 on average, with a standard error of 0.004), for 12% fewer parameters and a quarter of the cache. On the first two seeds 2 key/value heads came out clearly worse than 1 (+0.016 to +0.022), which I didn't expect, so I added a third seed to see whether it held up. It didn't: on seed 2 the 2-head model scored 2.143 through the cache, 0.017 better than the baseline and the best of all nine runs, while multi-query was 0.017 worse. Over three seeds 2 and 1 key/value heads cost about the same on average (+0.007 and +0.009), and what stands out is how noisy the 2-head runs are: a seed-to-seed standard deviation of 0.024 bits per character through the cache, against 0.003 for the baseline and 0.006 for multi-query. Part of the reason the seed-by-seed differences are so loose is that, unlike the weight-decay runs, a grouped model and the baseline don't start from the same weights for the same seed: the smaller attention projection takes fewer numbers from the random generator, so every later weight and every batch is different too (`--paired-init`, below, starts them from the same point). At this size the smaller cache barely shows in speed: cached sampling went from 0.954 to 0.862 ms per token with 1 key/value head (1,000 tokens, best of 3), since the work per token here is dominated by overhead, not by reading the cache. So the main model keeps one key/value head per query head, the default stays exactly as before (the same weights from the same seed), and the option is there for bigger models, where the cache is what runs out. The browser engine runs grouped checkpoints too (see below), so a grouped model can be put on a page with `export_web.py`. The tables, the timing and all six training logs are in [`results/gqa_eval.txt`](results/gqa_eval.txt).

### Paired starting weights

The grouped-query comparison above had a weak spot: a grouped model and the baseline on the same seed shared only the seed number, because the smaller attention projection takes fewer numbers from the random generator and shifts every weight and batch after it. `train.py --paired-init` fixes that. Each weight matrix is drawn from its own generator, seeded by the run's seed and the weight's name, and the fused attention projection is drawn one head at a time, so two models of different shapes start from the same weights wherever they have the same weight. A grouped model's key/value head g is the baseline's head g x (4 / N), the first query head it serves, so 2 key/value heads keep the baseline's heads 0 and 2 and drop 1 and 3. Then the global generator is reseeded, so both runs draw the same batches, dropout masks and evaluation batches. The distribution is the ordinary one (normal, std 0.02), but the draws are different, so `--paired-init` is a new starting point, not the old one rearranged, and it is off by default. I trained the main recipe with and without grouping this way on seeds 1337 and 1:

| Key/value heads | Init | Seed 1337 | Seed 1 | Through the cache: seed 1337 | Seed 1 | Against the baseline (cache) |
|---|---|---|---|---|---|---|
| 4 (baseline) | ordinary | 2.222 | 2.226 | 2.163 | 2.165 | |
| 2 | ordinary | 2.238 | 2.245 | 2.180 | 2.187 | +0.017, +0.022 |
| 4 (baseline) | paired | 2.226 | 2.237 | 2.166 | 2.179 | |
| 2 | paired | 2.232 | 2.233 | 2.171 | 2.171 | +0.005, -0.008 |
| 1 (multi-query) | ordinary | 2.227 | 2.233 | 2.166 | 2.172 | +0.003, +0.007 |
| 1 (multi-query) | paired | 2.236 | 2.237 | 2.179 | 2.177 | +0.013, -0.002 |

From paired starts the 2-head model lands within 0.008 bits per character of the baseline on both seeds, instead of 0.017-0.022 worse, and over the two seeds the difference is -0.002 through the cache (standard error 0.007) and +0.001 with default windows (0.005). So on these seeds the gap from the ordinary init was mostly the different starting draw, and paired runs find no cost to sharing keys and values between pairs of heads. Two seeds can't show that the noise is smaller in general, though: the paired baseline's seed 1 run came out 0.014 worse than the ordinary seed 1 run of the same recipe, which is how much the starting draw alone can move this recipe. Because paired runs score the same evaluation batches, their estimated losses during training also track each other closely (1.5476 against 1.5440 at step 4500 on seed 1337). The tables and all four training logs are in [`results/paired_gqa_eval.txt`](results/paired_gqa_eval.txt).

I then ran the same check for multi-query attention, 1 key/value head (its one head is the baseline's head 0), on the same two seeds. The paired baseline, trained again because checkpoints aren't committed, came out exactly as before, step for step. Here pairing didn't tighten anything: through the cache multi-query cost 0.013 bits per character on seed 1337 and gained 0.002 on seed 1, two differences 0.015 apart, where the ordinary init gave +0.003 and +0.007 on the same seed numbers. So with only one weight block different and the same batches and dropout masks, two seeds still disagree by more than the effect, and pairing alone isn't enough to make two-seed comparisons trustworthy at this size. Putting all five multi-query pairs together (three ordinary, two paired), it is worse than the baseline on four, by 0.008 bits per character on average (standard error 0.003), which agrees with the ordinary-init result: a small, real cost for a quarter of the cache. The table, both new training logs and the estimated losses step by step are in [`results/paired_mqa_eval.txt`](results/paired_mqa_eval.txt).

### Seed-to-seed spread

Every result above is one training run, and the seed alone (starting weights, batch order, dropout masks) changes the outcome. `seeds.py` trains one recipe once per seed and scores each checkpoint with `evaluate.py`. I trained the character model with both schedules on seeds 1, 2 and 3, 5,000 steps each on a 2-core CPU, and added the earlier seed-1337 runs from the schedule table:

| Schedule | Seed 1337 (earlier) | Seed 1 | Seed 2 | Seed 3 | **Mean bits/char** | Std (4 runs) |
|---|---|---|---|---|---|---|
| Constant 1e-3 | 2.341 | 2.318 | 2.300 | 2.315 | **2.319** | 0.017 |
| Warmup + cosine decay | 2.273 | 2.283 | 2.264 | 2.270 | **2.273** | 0.008 |

With three fresh seeds each, both schedules have a standard deviation of 0.009-0.010 bits per character and a range of 0.018. The schedule still helps on every seed, but by 0.046 bits (2.0%) on average, not the 0.068 (2.9%) the single runs showed: seed 1337 happened to be the worst constant run of the four. A 0.010 gap, like the weight-tying one, is inside the spread. The logs, with every run and the summary, are [`results/seeds_constant.txt`](results/seeds_constant.txt) and [`results/seeds_cosine.txt`](results/seeds_cosine.txt).

### Best-estimated step or last step

`train.py` keeps the step whose validation loss looks lowest, but that loss is estimated from 50 random batches. In four runs (both schedules, seeds 1 and 1337) it picked step 4,500 over step 5,000, and every time the last step was the better model on the full validation split:

| Run | Picked step | Bits/char (picked, `ckpt.pt`) | Bits/char (last step, `final.pt`) | Last - picked |
|---|---|---|---|---|
| Constant, seed 1 | 4500 | 2.318 | 2.305 | -0.013 |
| Constant, seed 1337 | 4500 | 2.332 | 2.319 | -0.014 |
| Warmup + cosine, seed 1 | 4500 | 2.283 | 2.273 | -0.010 |
| Warmup + cosine, seed 1337 | 4500 | 2.272 | 2.264 | -0.008 |

The pick costs about 0.011 bits per character when it goes wrong, about one seed-to-seed standard deviation. Seeds 2 and 3 already picked step 5,000 for both schedules, so scoring the last step for seeds 1-3 gives a mean of 2.307 (std 0.008) for the constant rate and 2.269 (std 0.005) for warmup + cosine: the schedule gain is 0.038 bits (1.6%), and the spread between seeds is smaller once the pick is taken out. Seed 1337 was rerun on the current PyTorch version, so it differs slightly from the earlier tables. The logs are in [`results/pick_final.txt`](results/pick_final.txt). `train.py` now prints this comparison itself at the end of every run; rerunning seed 1 of both schedules gave exactly the numbers above ([`results/full_eval.txt`](results/full_eval.txt)).

### Averaging the weights (EMA)

`train.py --ema DECAY ...` keeps an exponential moving average of the weights alongside training and saves it as `ema-DECAY.pt`. The average draws no random numbers, so one run gives `final.pt` and every average from exactly the same training trajectory, a comparison with no seed noise in it. On the main recipe (seed 1337), each average minus the last step:

| Decay | Averages about the last | Default windows | Through the cache |
|---|---|---|---|
| 0.99 | 100 steps | -0.005 | -0.006 (2.159 against 2.165) |
| 0.995 | 200 steps | -0.005 | -0.005 |
| 0.998 | 500 steps | +0.001 | +0.001 |
| 0.999 | 1,000 steps | +0.015 | |

A short average helps a little, and a long one hurts: with cosine decay the learning rate is still about twice its final value 1,000 steps before the end (1.9e-4 against 1.0e-4), and the model was clearly worse then (estimated val loss 1.565 at step 4,000 against 1.540 at 5,000), so a long memory drags those weights back in. The training log and all the scores are in [`results/ema_eval.txt`](results/ema_eval.txt).

To see whether the small gain holds beyond one trajectory, I trained seeds 1 and 2 of the same recipe with `--ema 0.99 0.995` (side by side, one thread each). Their last steps score the same as the earlier seed 1 and 2 runs of this recipe, so the averages are compared with the same models as before. Each average minus the last step of its own run, in bits per character:

| Decay | Scored | Seed 1337 | Seed 1 | Seed 2 | Mean | Standard error |
|---|---|---|---|---|---|---|
| 0.99 | default windows | -0.005 | -0.008 | -0.004 | **-0.006** | 0.001 |
| 0.99 | through the cache | -0.006 | -0.009 | -0.003 | **-0.006** | 0.002 |
| 0.995 | default windows | -0.005 | -0.008 | -0.004 | -0.006 | 0.001 |
| 0.995 | through the cache | -0.005 | -0.008 | -0.003 | -0.005 | 0.002 |

Decay 0.99 beats the last step on all three seeds, both ways of scoring, by about 4 standard errors, and it is a hair ahead of 0.995 on every seed (0.0003-0.0008 through the cache). Through the cache the three averages score 2.159, 2.156 and 2.157 bits per character, against 2.165, 2.165 and 2.160 for the last steps. It is small, about half of what weight decay 0.2 gained over no decay (0.013), but it is free: one extra copy of the weights, no random numbers, and the run is otherwise unchanged. So the 0.99 average should become the main checkpoint. Both new runs, with the scores, are in [`results/ema_seeds_eval.txt`](results/ema_seeds_eval.txt).

### How much of the context window it uses

`evaluate.py --by-context` splits the full-split score by how many characters each prediction could see. Scored with back-to-back 64-character windows (the default, the same conditions as training), every context length from 1 to 64 gets the same number of targets, so the learned-position checkpoint's 2.327 bits per character breaks down as:

| Context (chars) | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 |
|---|---|---|---|---|---|---|---|
| Share of targets | 1.6% | 1.6% | 3.1% | 6.3% | 12.5% | 25.0% | 50.0% |
| Bits/char | 3.662 | 3.025 | 2.602 | 2.393 | 2.331 | **2.265** | **2.267** |

The first few characters of context matter most: going from 1 to 3-4 saves a full bit. After about 16 characters the curve is flat: 17-32 and 33-64 score the same, and in 8-character bins the second half of the window wanders between 2.24 and 2.30 bits without a trend. So this model uses roughly the last line of text and gets nothing measurable from the rest of its 64-character window, which fits the [limitation](#limitations) that it loses track of speakers. It also fits the earlier finding that restarting the key/value cache from the newest half of the window costs nothing. The output is in [`results/context_eval.txt`](results/context_eval.txt).

The BPE model's 64-token window holds about 120 characters, so I wanted to know whether it uses the extra text. Counting context in tokens doesn't answer that, because a token is anywhere from one to several characters. `evaluate.py --by-context chars` counts the characters each prediction could see instead and reports bits per character for each bucket, so both models go on the same axis:

| Context (chars) | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-128 | 129-256 |
|---|---|---|---|---|---|---|---|---|---|
| Characters, bits/char | 3.662 | 3.025 | 2.602 | 2.393 | 2.331 | 2.265 | 2.267 | | |
| BPE, bits/char | 3.152 | 2.954 | 2.504 | 2.257 | 2.202 | 2.166 | **2.146** | 2.150 | 2.170 |
| BPE, share of targets | 0.7% | 0.9% | 1.8% | 3.5% | 6.7% | 13.4% | 26.7% | 44.7% | 1.6% |

The BPE model flattens out only a little later: it still gains 0.02 bits from 17-32 to 33-64 characters, but the 65-128 characters that only it can see score no better than 33-64. So its 6.4% lead doesn't come from reaching further back: it is 0.10-0.14 bits per character better at every context length from 5 characters on. That comparison isn't perfectly controlled, because the two models predict different things in each bucket (a BPE target is a whole token, often the rest of a word), but the flat right-hand side holds for both. Counted in tokens, the BPE model's loss is lowest at 9-16 tokens (4.005 bits per token) and a little higher at 33-64 (4.075). The output, and the BPE checkpoint's training run (retrained here with the same losses at every eval as before), are in [`results/context_eval_chars.txt`](results/context_eval_chars.txt).

### Where the bits go

`evaluate.py --by-class` splits the full-split score by the kind of character being predicted: the first letter of a word, a letter inside a word, a space, a newline or punctuation, with capitals kept apart from lowercase letters. A letter counts as inside a word when it follows a letter, or an apostrophe that follows a letter, so "I'll" is one word and "'tis" starts at its "t". It prints the best bigram counted from the training text next to the checkpoints, so each row also shows what context beyond one character buys:

| Character | Share of characters | Bigram (counted) | Learned (`ckpt.pt`) | Main model (`rope.pt`) | Share of the main model's bits |
|---|---|---|---|---|---|
| Word start, lowercase | 14.3% | 4.317 | 4.043 | 4.000 | 25.7% |
| Word start, capital | 3.9% | 5.229 | 4.742 | 4.681 | 8.2% |
| Inside a word, lowercase | 52.1% | 3.521 | 2.009 | **1.864** | 43.7% |
| Inside a word, capital | 5.3% | 4.681 | 2.902 | 2.850 | 6.8% |
| Space | 14.9% | 1.927 | 0.738 | **0.643** | 4.3% |
| Newline | 4.0% | 1.797 | 0.954 | 0.925 | 1.7% |
| Punctuation | 5.5% | 5.775 | 3.911 | 3.873 | 9.6% |
| All | 100% | 3.581 | 2.327 | 2.222 | 100% |

Choosing the next word is the hard part. Word starts are 18.2% of the characters but a third (33.9%) of the main model's bits, at about 4 bits each, and they are where the GPT gains least over a bigram: 6-11% fewer bits, against 43-47% fewer for lowercase letters inside a word and 62-67% fewer for spaces. Once a word has started, the model mostly knows how to spell it and when it ends. Capitals inside a word are almost all (99%) in the speaker names on their own lines (`ROMEO:`), which the model can finish once it has seen the first letter or two. Most of what the main model gained over the learned-position one is spelling: of its 0.104 bits per character, 0.076 (72%) comes from letters inside words and 0.014 (14%) from spaces, and only 0.009 from word starts. Punctuation is the worst class per character (3.9 bits), but it is rare, so it holds under a tenth of the bits. The output is in [`results/class_eval.txt`](results/class_eval.txt).

### Which characters use the long context

Given both `--by-class` and `--by-context`, `evaluate.py` crosses the two and prints bits per character for every kind of character at every context length, from the same back-to-back windows as the main score. The short-context cells there are small and noisy (capitals, newlines and punctuation with 1 or 2 characters of context have 61-98 examples each, with standard errors of up to about 0.3 bits), so for the main model I also scored the whole split once per window with `--window N --stride 1`, where every prediction sees exactly N characters:

| Exactly this much context (chars) | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Word start, lowercase | 4.346 | 4.214 | 4.096 | 4.021 | 3.990 | 3.977 | 3.978 |
| Word start, capital | 5.307 | 4.973 | 4.762 | 4.688 | 4.671 | 4.669 | 4.663 |
| Inside a word, lowercase | 3.643 | 2.913 | 2.074 | 1.816 | 1.801 | 1.799 | 1.801 |
| Inside a word, capital | 4.614 | 4.159 | 3.032 | 2.804 | 2.807 | 2.811 | 2.818 |
| Space | 1.789 | 1.240 | 0.773 | 0.685 | 0.640 | 0.597 | 0.581 |
| Newline | 1.742 | 1.313 | 1.231 | 1.167 | 1.090 | 0.838 | **0.730** |
| Punctuation | 5.789 | 5.310 | 4.413 | 3.945 | 3.802 | 3.777 | 3.769 |
| All | 3.626 | 3.064 | 2.420 | 2.218 | 2.188 | 2.167 | 2.161 |

Spelling is finished after about 8 characters: letters inside a word score the same, within 0.02 bits, with 8 characters of context as with 64. Word starts barely move with context at all. They go from 4.35 to 4.02 bits within 8 characters and then gain only 0.04 more, so more context isn't what would help this model pick its next word. The characters that keep improving across the whole window are the ones that end things. A newline costs 1.09 bits with 16 characters of context, 0.84 with 32 and 0.73 with 64, because the model has to see where the line began to know when a line of verse is long enough (checked in [Where the newlines fall](#where-the-newlines-fall)). Of the 0.027 bits per character the model gains from 16 to 64 characters, 54% comes from newlines (4% of the characters) and 33% from spaces, and 8% from word starts. The one-pass crossed table from `--by-class --by-context` shows the same thing on both checkpoints: newlines drop from 1.15 bits at 9-16 characters to 0.75-0.80 at 33-64, while lowercase word starts end up within 0.01 bits of where they were at 9-16. The output, with the per-cell counts and standard errors, is in [`results/class_context_eval.txt`](results/class_context_eval.txt). A `--window N --stride 1` run gets slower as N grows; the 16-character one took 50 seconds on the 2-core CPU.

### Where the newlines fall

`evaluate.py --by-newline` splits the newlines by where they fall in the play. Tiny Shakespeare is a run of speeches, each a speaker's name on its own line, then the lines of the speech, then a blank line, so every newline is one of four kinds: the one after a name (`ROMEO:`), the end of a line when the speech goes on, the end of a speech's last line, and the blank line between speeches. A line ending in a colon only counts as a name if a blank line comes before it, so the 161 lines of verse that end in a colon stay lines of verse. For each kind it gives the bits per character, split by whether the prediction could see back to the newline where its line began, and then the newlines that end a line (both kinds) grouped by how long the line is. For the main model, with every prediction seeing exactly 16, 32 or 64 characters (`--window N --stride 1`):

| Newline | Count | Mean line length | 16 chars | 32 chars | 64 chars |
|---|---|---|---|---|---|
| After a speaker's name | 939 | 8.7 | 0.004 | 0.003 | 0.005 |
| End of a line, the speech goes on | 1,676 | 41.0 | 2.363 | 1.674 | **1.427** |
| End of a speech | 921 | 32.8 | 0.376 | 0.435 | 0.430 |
| Blank line | 939 | 0 | 0.604 | 0.577 | 0.506 |
| All newlines | 4,475 | 23.9 | 1.090 | 0.838 | 0.730 |

The newline after a name is free, and the end of a speech is cheap, because 97.5% of last lines end in `.`, `?` or `!` (against 15.2% of the lines that go on). The lines that go on are where newlines are hard: on the default back-to-back score they are 37% of the newlines but 77% of the newline bits, and almost all of what the longer window gains on newlines is in them. Grouped by line length, each row below is the same newlines in every column, so reading along a row shows what more context does to the same predictions. In the cells in bold, the prediction could see where the line began (in the 9-16 and 25-32 rows, 80-81% of them could when the window is the line's own length):

| Line length (chars) | Line ends | 16 chars | 32 chars | 64 chars |
|---|---|---|---|---|
| 1-8 | 25 | **1.760** | **1.539** | **1.570** |
| 9-16 | 138 | **2.141** | **2.173** | **2.122** |
| 17-24 | 217 | 0.682 | **1.631** | **1.582** |
| 25-32 | 199 | 0.701 | **1.320** | **1.488** |
| 33-40 | 685 | 1.516 | 0.880 | **1.115** |
| 41-48 | 1,022 | 1.805 | 1.097 | **0.738** |
| 49-56 | 301 | 2.602 | 1.723 | **0.975** |
| 57-64 | 10 | 1.267 | 0.912 | **0.598** |

So the model does keep track of how far into the line it is, but seeing the start of a line doesn't simply make its newline cheaper. Lines of up to 24 characters can be seen whole at both 32 and 64, and going from 32 to 64 moves them by 0.05 bits at most (their standard errors are 0.13-0.52). Lines of 41-56 characters only come into view at 64, and their 1,323 newlines drop from 1.239 bits to 0.792. But lines of 33-40 characters, which also come into view at 64, get dearer, from 0.880 to 1.115, and lines of 17-32 characters go from 0.69 bits to 1.48 when the window grows from 16 to 32 and their start comes into view. The commonest length is 41-48 characters, and once the model can see that a line is still shorter than that, it bets against ending it there. Even without the start, a longer window tells it something: from 16 to 32 characters, lines of 33-56 are out of view either way, but their newlines get 0.6-0.9 bits cheaper, because 32 characters with no newline already says the line is at least that long. It pays off overall because most lines are long ones: over all 2,597 line-ending newlines the cost falls from 1.658 bits to 1.235 and then 1.074. The output, with the counts on each side of the split and the standard errors, is in [`results/newline_eval.txt`](results/newline_eval.txt). The 32- and 64-character runs took 102 and 239 seconds on the 2-core CPU.

### Syllables or characters?

Verse is measured in syllables, not letters: iambic pentameter is ten syllables (eleven with a soft ending), whatever the spelling. So knowing that the model tracks how long a line is in characters left the question of whether it counts something closer to syllables. `evaluate.py --by-syllables` counts each line's syllables from its spelling (`word_syllables`: runs of vowels, a silent final "e", silent "-ed" and "-es", a few vowel pairs that are two syllables, and an apostrophe dropping a vowel, so "lov'd" is one). On 40 random line ends from the validation split that I counted by hand, it gets 35 exactly right (34 before I fixed "-cial", the one rule I changed after seeing them), and the rest are off by one, or two once, mostly compounds like "elsewhere", "farewell" and "something". It finds ten syllables in 966 of the 2,597 line ends, by far the commonest count. Then each line-ending newline is compared with the newlines of other lines of exactly the same length in characters that end the same way (the speech goes on, or it ends): the "vs same" column is how many bits dearer or cheaper the newline is than those. If the model only counted characters, every row would be about zero. For the main model, with every prediction seeing exactly 64 characters (`--window 64 --stride 1`, so every line start is in view):

| Syllables | Line ends | Line length | Bits/char | vs same length | vs same length and words | Verse speeches only |
|---|---|---|---|---|---|---|
| 7 or fewer | 526 | 20.4 | 1.683 | +0.042 | +0.026 | +0.030 |
| 8 | 66 | 34.0 | 1.053 | +0.016 | +0.090 | -0.308 |
| 9 | 90 | 38.2 | 1.199 | +0.147 | +0.175 | +0.155 |
| 10 | 965 | 41.3 | **0.836** | **-0.116** | -0.100 | -0.052 |
| 11 | 579 | 43.7 | 0.856 | -0.030 | -0.029 | +0.025 |
| 12 | 210 | 45.8 | 1.019 | +0.138 | +0.146 | +0.089 |
| 13 or more | 148 | 48.9 | 1.326 | **+0.430** | **+0.372** | +0.200 |

At first sight, syllables matter: at the same length, a line of 13 or more syllables ends with a newline 0.43 bits dearer (standard error 0.10), and a line of ten with one 0.12 bits cheaper (0.04). It isn't just more words in the same space either: holding the number of words fixed as well barely changes the column, while grouping by words with syllables held fixed leaves every row within 0.12 bits of zero. Shuffling the syllable counts among lines of the same length, ending and word count, the gap between 12+ and 10-11 syllables (0.31 bits) came up in 1 of 5,000 shuffles.

But it is mostly prose. Verse starts every line with a capital, while prose is broken wherever the page ran out, so `prose_speeches` calls a speech prose if any of its lines starts in lowercase. Prose speeches hold 16% of the line ends (427 of 2,597) but 61% of those with 13 or more syllables, and their newlines are much dearer at any length (1.3-2.3 bits a row), because a prose line can stop anywhere. Inside verse speeches alone (last column), the rows shrink to within about 2 standard errors of zero (0.13-0.14 for 12 and 13+), and the 12+ against 10-11 gap of 0.14 bits came up in 251 of 5,000 shuffles. The learned-position model shows the same: +0.47 for 13+ syllables over all lines, +0.12 in verse only, where its 12+ gap (0.05 bits) came up in 1,603 of 5,000. So the model doesn't seem to be counting to ten. What it has learned is closer to "this looks like prose", for which lots of syllables packed into a line is a clue. The ten-syllable row in verse (-0.052, standard error 0.044) leaves room for a small effect this many lines can't show. All five tables, for both checkpoints and with standard errors, are in [`results/syllable_eval.txt`](results/syllable_eval.txt). Scoring both checkpoints took 533 seconds on the 2-core CPU.

### How soon a speech reads as prose

If the extra cost of prose newlines comes from the model mistaking prose for verse, it should be worst before it has seen any sign of prose and get better once it has. `evaluate.py --by-speech-line` groups the line ends by their place in the speech (the first line after the speaker's name, the second, and so on), verse and prose speeches apart, and compares each newline with every line end, verse or prose, on a line of the same length that ends the same way. It also splits the prose line ends by whether the prediction could see a line of the same speech that starts in lowercase, which is the clue `prose_speeches` itself goes by. For the main model, with every prediction seeing exactly 64 characters (`--window 64 --stride 1`, so every line start is in view), with standard errors in brackets:

| Line of speech | Verse line ends | vs same length | Prose line ends | Bits/char | vs same length |
|---|---|---|---|---|---|
| 1 | 812 | -0.153 (0.045) | 104 | 2.449 | **+1.182** (0.184) |
| 2 | 342 | -0.028 (0.078) | 103 | 1.519 | +0.475 (0.126) |
| 3 | 240 | -0.108 (0.081) | 49 | 1.246 | +0.283 (0.214) |
| 4 | 157 | -0.233 (0.102) | 37 | 1.296 | +0.419 (0.197) |
| 5 or later | 611 | -0.068 (0.063) | 129 | 1.412 | +0.287 (0.144) |
| All | 2,162 | -0.110 (0.030) | 422 | 1.664 | +0.564 (0.078) |

The first line of a prose speech is where the model pays most: its newline costs 1.18 bits more than a line of the same length that ends the same way, while from the second line on the extra cost is 0.28-0.48 bits. So it does change its bet after one line, but it never gets prose lines down to what verse lines cost. The clue split says why. On the second line and later, the prose line ends whose prediction could see a lowercase line start cost +0.42 to +0.67 bits extra, and the ones that couldn't cost about what a verse line does (-0.36 to +0.08, from only 10-60 line ends a row). The second group are lines that start with a capital, since a line that starts in lowercase always has its own start in view, so this split mostly sorts prose lines into ones that look like verse and ones that start mid-sentence. Seeing the clue doesn't make a mid-sentence line's newline cheap: a prose line that starts mid-sentence can stop anywhere, and no clue can fix that. The learned-position model has the same shape, a little bigger (+1.40 on the first line, +0.39 to +0.70 later, +0.73 over all prose). Both tables for both checkpoints are in [`results/speech_line_eval.txt`](results/speech_line_eval.txt). Scoring both checkpoints took 6.4 minutes on the 2-core CPU.

### Who is speaking

The first line of a prose speech is where its newline is dearest, and at that point the model has little to go on except the speaker's name and the line itself. If it had learned that some characters (clowns, servants) usually speak in prose, the name alone should move its bet. `evaluate.py --swap-speaker` tests that directly. It takes the three speakers of the training text who speak in prose most often and the three who do least, among those with 40 or more speeches and names short enough (8 characters) to fit in the 64-character window beside a full prose line: Clown (62% of 64 speeches in prose), POMPEY (53% of 58) and LUCIO (45% of 101), against WARWICK, YORK and HASTINGS (none of their 98, 58 and 54). Then it re-scores the first line of every speech in the validation split with each of those names in place of the real one, from the same 64 characters of text otherwise, so the name is the only thing that changes. The validation split is mostly *The Taming of the Shrew* and *The Tempest*, whose speakers hardly appear in the training text, so swapping names is a cleaner test than grouping the lines by who speaks them. For the main model, bits on the first line's newline, with "vs own" the change from the real name, line by line, and standard errors in brackets:

| Name | Verse first lines (809) | vs own | Prose first lines (104) | vs own |
|---|---|---|---|---|
| own name | 0.962 | | 2.449 | |
| Clown | 1.111 | +0.149 (0.013) | 2.513 | +0.064 (0.024) |
| POMPEY | 1.082 | +0.120 (0.010) | 2.527 | +0.078 (0.020) |
| LUCIO | 0.941 | -0.021 (0.006) | 2.441 | -0.007 (0.023) |
| WARWICK | 1.100 | +0.138 (0.012) | 2.511 | +0.062 (0.025) |
| YORK | 0.987 | +0.025 (0.007) | 2.462 | +0.013 (0.025) |
| HASTINGS | 0.980 | +0.018 (0.007) | 2.505 | +0.057 (0.021) |
| **prose speakers - verse speakers** | **+0.023** (0.003) | | **+0.001** (0.009) | |

The name does matter: changing it moves the newline by up to 0.15 bits on average, and every swap but LUCIO costs bits, so the real name helps. But it doesn't move the bet towards prose or verse. Under the prose speakers' names, prose first lines cost the same as under the verse speakers' (+0.001 bits, standard error 0.009), which is nothing next to the 1.18 bits extra a first prose line costs. Verse lines get 0.023 bits dearer, the expected direction, but far less than the differences between single names in the same group (Clown and WARWICK both cost about 0.14 bits more on verse lines, LUCIO 0.02 less). The rest of the line hardly notices the name: every name stays within 0.013 bits per character of the real one. With five names a side (adding Shepherd and MERCUTIO against JULIET and CLARENCE), the main model's prose gap becomes -0.018 (0.005), the right way but still tiny. The learned-position model goes the wrong way: under the prose speakers' names its prose first-line newlines cost 0.263 bits more (0.020), mostly because POMPEY and LUCIO cost it about 0.38 bits each. The standard errors are over lines, not over names, and the differences between names are much bigger than them, so the honest reading is that neither model has learned which characters speak in prose. The name changes its bet in ways that depend on the particular name, not on how that character talks. Both tables are in [`results/speaker_swap_eval.txt`](results/speaker_swap_eval.txt). Scoring both checkpoints took 13 seconds on the 2-core CPU, since only the first lines are scored.

### A 32-character window

If the character model gets nothing from characters more than about 32 back, training it with a 32-character window should cost nothing. I trained the `small` config with `--block-size 32 --batch-size 64` (the same 2,048 characters per step, so the same amount of text overall) next to the default 64-character window, 5,000 steps each, on seeds 1337 and 1. The number that compares them depends on how they are scored:

| Scored with | Seed | 64-char window | 32-char window | 32 - 64 |
|---|---|---|---|---|
| Back-to-back windows (the default) | 1337 | 2.319 | 2.350 | +0.031 |
| | 1 | 2.305 | 2.359 | +0.054 |
| A full window for every prediction (`--stride 1`) | 1337 | 2.278 | **2.252** | -0.026 |
| | 1 | 2.273 | **2.267** | -0.006 |
| The last 32 characters for both (`--window 32 --stride 1`) | 1337 | 2.270 | 2.252 | -0.018 |
| | 1 | **2.258** | 2.267 | +0.009 |

The default score makes the short window look worse, but that is the scoring, not the model: with back-to-back windows half of the 32-window model's targets see 16 characters or fewer, against a quarter for the 64-window model. Bucket by bucket (`--by-context chars`), the 32-window model is level with or better than the 64-window one at every length it has, except 9-16 characters on seed 1. Text generation always has a full window once it gets going, which is what `--stride 1` measures, and there the 32-character window is 0.016 bits per character better on average, which is inside the seed-to-seed noise. The clearest result is that the 64-window model itself scores better when it is only given the last 32 characters (2.270 against 2.278, and 2.258 against 2.273), so the far half of its window doesn't just go unused, it hurts slightly. The 32-window runs also trained a little faster: 14.3 against 16.2 minutes for seed 1337, and 17.7 against 19.1 for seed 1, which shared the CPU with the test suite for part of the run. I kept 64 as the default window. The logs and every table are in [`results/window_eval.txt`](results/window_eval.txt).

### Rotary position embeddings

`train.py --pos-emb rope` drops the learned table of 64 position vectors and instead rotates each attention head's queries and keys by an angle that grows with position (see [More options](#more-options)), so attention depends on how far apart two characters are rather than on where they sit in the window. I trained the `small` config both ways on two seeds, 5,000 steps with a constant learning rate on a 2-core CPU, the two runs of each seed side by side with one thread each. The learned runs reproduced the earlier seed-1337 and seed-1 logs exactly. Bits per character of the last step, on the full validation split, scored three ways:

| Seed | Positions | Parameters | Back-to-back windows (default) | A full window for every prediction (`--stride 1`) | Through the cache (`--kv-cache`) |
|---|---|---|---|---|---|
| 1337 | learned | 816,705 | 2.319 | 2.278 | 2.265 |
| 1337 | **rotary** | 808,513 | **2.263** | **2.198** | **2.198** |
| 1 | learned | 816,705 | 2.305 | 2.273 | 2.253 |
| 1 | **rotary** | 808,513 | **2.285** | **2.222** | **2.223** |
| Mean | rotary - learned | -8,192 | -0.038 (1.6%) | -0.066 (2.9%) | -0.049 |

Rotary positions won on both seeds and every way of scoring, with 1% fewer parameters, though the gap moves a lot between the two seeds (0.056 and 0.020 bits on the default score), so two seeds only pin it down roughly. The gap is biggest when every prediction gets a full window, and `--by-context chars` shows why: the rotary models are 0.03-0.06 bits worse with only 2-4 characters of context, and 0.03-0.07 better from 17 characters on, the part of the window the learned model gets nothing from (see [above](#how-much-of-the-context-window-it-uses)). My guess is that a learned position vector tells the model it is at the start of a window, which rotation can't, since it only gives distances.

The sliding cache costs nothing: scoring through it matches the full-window score to 0.001 bits, so the extra history left in deeper layers' cached keys neither helps nor hurts, and cached sampling gets full-window quality on every token instead of 32 to 64 characters. It is slower per step, though, because every cached key is rotated again for its new place each time the window moves: 0.92 ms per token against 0.76 for the learned model's cache (1,000 tokens, best of 3), and training took 10-13% longer (19.6 against 17.8 minutes, 15.6 against 13.8). The seed-1337 rotary model, retrained for the same 5,000 steps as the learned one, became the committed main model, `checkpoints/rope.pt`, which `sample.py`, `app.py` and the browser demo all use (it has since been replaced by the same model trained with warmup + cosine decay, below, and then with weight decay 0.2 as well). Scored the way the demo writes (`--kv-cache`) it was 0.074 bits per character better than the learned checkpoint it replaced (2.198 against 2.272), and in the browser its writing session slides instead of restarting (about 1.3 ms per token in Node against 1.5-1.8 for the learned model, which re-primes 32 characters every 32). The training logs, every table and a cached sample from the rotary model are in [`results/rope_eval.txt`](results/rope_eval.txt), and its training log alone in [`results/train_log_rope.txt`](results/train_log_rope.txt).

Warmup and cosine decay helped the learned model, so I trained the rotary model with `--lr-schedule cosine` on the same two seeds (`seeds.py`, both seeds side by side with one thread each, about 21 minutes) to see whether the two gains add up:

| Seed | Rotary, constant | Rotary, warmup + cosine | Through the cache, constant | Through the cache, warmup + cosine |
|---|---|---|---|---|
| 1337 | 2.263 | **2.237** | 2.198 | **2.179** |
| 1 | 2.285 | **2.236** | 2.223 | **2.173** |
| Mean gain | | -0.038 (1.6%) | | -0.035 (1.6%) |

The schedule helps the rotary model on both seeds and both ways of scoring, by about as much as it helped the learned model on the same two seeds (0.043 bits on the default score). Together the two changes take 0.076 bits per character off the learned constant-rate model, against 0.081 if their separate gains simply added, which is well inside the seed-to-seed noise, so as far as two seeds can tell they don't overlap. The two cosine runs also landed much closer together (2.237 and 2.236, against 2.263 and 2.285 at a constant rate). The logs and tables are in [`results/rope_cosine_eval.txt`](results/rope_cosine_eval.txt); `seeds.py --kv-cache` gives the cached score for a whole sweep.

So the main model is now the seed-1337 rotary model trained with warmup + cosine decay. Retrained on both cores it took 11.5 minutes and scored 2.237 bits per character (loss 1.5509 against 1.5507 for the one-thread run in the table). Through the cache, the way the demo writes, it is 2.178 against 2.198 for the constant-rate model it replaced and 2.272 for the learned one. Its log, the scores of all three and a sample are in [`results/train_log_rope_cosine.txt`](results/train_log_rope_cosine.txt). It has since been retrained with weight decay 0.2 on its matrices (see [Weight decay](#weight-decay)), which took it to 2.222 and 2.162.

### Malay text

To see how the model does on a language other than Shakespeare's English, `prepare_malay.py` builds a Malay training text from Malay Wikipedia, the same size as Tiny Shakespeare. It reads 64 pages of 100 articles spread evenly through the November 2023 dump (368,628 articles) through the Hugging Face datasets-server API, keeps only the prose (it stops at "Rujukan", "Lihat juga" and the other end sections, drops headings, lists and anything that isn't printable ASCII, such as Jawi script), drops bot-made stubs with under 500 characters of prose left, and interleaves the pages' articles until the text reaches 1.1M characters. Only 1,465 of the 6,400 articles it reads survive the cleaning, and 401 of those are used. The result is 1,095,947 characters with 95 distinct characters. Wikipedia text is CC BY-SA, so it is built on your machine rather than committed.

I trained the `small` config on it with each tokenizer, with the same settings as the Shakespeare comparison (5,000 steps, constant learning rate, seed 1337, 2-core CPU):

| Dataset | Tokenizer | Vocab | Parameters | Chars/token (val) | Val - train loss (nats/token) | **Bits/char** |
|---|---|---|---|---|---|---|
| Tiny Shakespeare | Characters | 65 | 816,705 | 1.00 | 0.21 | **2.327** |
| Tiny Shakespeare | BPE | 512 | 931,584 | 1.88 | 0.47 | **2.177** |
| Malay Wikipedia | Characters | 95 | 824,415 | 1.00 | 0.15 | **2.240** |
| Malay Wikipedia | BPE | 512 | 931,584 | 2.15 | 0.76 | **2.124** |

BPE helps on Malay too, by 5.2% (6.4% on Shakespeare). The same 256 merges cover more Malay text, 2.15 characters per token against 1.88, because Malay builds words from a few regular affixes and the tokenizer finds them: ` ber`, ` ter`, ` peng`, ` meng`, ` mem`, `kan` and `nya` all became tokens, along with whole words such as ` merupakan` and ` daripada`. The BPE model overfits much more on Wikipedia, though: by the last step its training loss was 0.76 nats per token below its validation loss, because each validation article brings names, places and numbers the training articles never had. Unlike the four runs in the best-step table above, here the last step (2.126) scored a little worse than the picked step (2.124), though by much less than the seed noise. The bits per character can't say which language is easier, because the texts differ in more than language (95 characters against 65, encyclopedia prose against verse). The BPE model's sample is mostly real Malay words; the character model makes up more of its own ("penumpuran", "pengaringan"), and neither makes sense. The evaluation, the learned merges and samples are in [`results/malay_eval.txt`](results/malay_eval.txt), and the training logs in [`results/train_log_malay.txt`](results/train_log_malay.txt) and [`results/train_log_malay_bpe.txt`](results/train_log_malay_bpe.txt).

The Malay BPE model also runs in the browser, on a page written in Bahasa Melayu: [`docs/malay.html`](docs/malay.html) (see below).

### Sampling: temperature, top-k and top-p

The validation score says how good the model's probabilities are; how the text reads also depends on how those probabilities are sampled. With `--top-p` (nucleus sampling, see [More options](#more-options)) I measured both sides of the trade-off on the learned-position checkpoint (`checkpoints/ckpt.pt`): how many of the 65 characters the nucleus keeps on the validation split, and what 40,000 generated characters per setting (8 rows of 5,000, seed 1337, `--kv-cache`) look like. "Real words" is the share of generated words (runs of letters, lowercased) that appear in the training split, "distinct" is distinct words over all words, and "bits/char" is the plain model's own surprise at the text it wrote.

| Setting | Real words | Distinct | Bits/char of its own text |
|---|---|---|---|
| Temperature 1.0, nothing cut | 84.8% | 28.4% | 2.108 |
| Top-k 10 | 89.4% | 21.9% | 1.919 |
| Top-p 0.95 | 90.0% | 22.7% | 1.909 |
| Temperature 0.8 | 91.5% | 20.3% | 1.827 |
| Top-p 0.9 | 92.4% | 19.2% | 1.820 |
| Top-p 0.8 | 95.2% | 14.2% | 1.687 |
| Temperature 0.8 + top-p 0.9 | 95.7% | 13.7% | 1.652 |

At top-p 0.9 the nucleus keeps 6.3 characters on average (median 4, at most 32), and a single character for 19.6% of predictions, so the cut really does adapt to how sure the model is. Every way of cutting the tail moves along the same line, though: more real words, fewer distinct ones. Top-p 0.95 beats top-k 10 slightly on both counts, but top-p 0.9 and temperature 0.8 land in about the same place. So top-p is a cleaner knob, not a free improvement. Full output in [`results/top_p.txt`](results/top_p.txt).

A sample from the main model (`python sample.py --prompt "ROMEO:" --temperature 0.8 --tokens 600 --kv-cache --seed 1337`, cut at the last whole speech):

```
ROMEO:
O, he may make me a sake our farmious rather,
And he is a restrous heart hard in the number heart,
Our already graces than thy brother to well.

ANGELO:
My lord, what is not or well we know
Dear the gods parts in my house? and there I
your highness childing and which been vast,
With wearing bear to die too you have hided
The fair of the please. Good sir, lord!

LADY ANNE:
Sir, you should him, thou content him myself.

GLOUCESTER:
Lords, sir, become as their grave not be wrongs
A businent hands; must not found that I would
These powers sentleman, to be a proud look.
```

It has learned the play format, line lengths, punctuation and many real words from raw characters alone. The meaning does not hold together, which is expected at this size (see [Limitations](#limitations)).

## Quick start

```bash
pip install -r requirements.txt

python sample.py --prompt "ROMEO:" --temperature 0.8   # use the trained model (checkpoints/rope.pt)
python bigram.py                                       # baseline, ~10 seconds, scored in bits per character at the end
python bigram.py --counts-only                         # the best possible bigram, counted instead of trained, ~1 second
python train.py --config small --pos-emb rope --lr-schedule cosine --weight-decay 0.2 --max-iters 5000 --out checkpoints/mine   # train it yourself on CPU, ~12 minutes
```

The dataset downloads automatically on first run. Two trained small models are included: `checkpoints/rope.pt`, the rotary-position model trained with warmup + cosine decay and weight decay 0.2 that `sample.py`, `app.py` and the demo use by default, and `checkpoints/ckpt.pt`, the learned-position model it replaced, which `evaluate.py` scores by default and the comparisons below use as their baseline (`python sample.py --ckpt checkpoints/ckpt.pt` samples from it).

### More options

```bash
python train.py --config full --device cuda --out checkpoints/full   # 10.8M-parameter model on a GPU
python train.py --data my_text.txt --out checkpoints/mine            # train on your own text
python prepare_malay.py                                              # build data/malay.txt from Malay Wikipedia (~20 s)
python train.py --config small --data data/malay.txt --out checkpoints/malay --tokenizer bpe   # train on Malay
python evaluate.py --data data/malay.txt checkpoints/malay/ckpt.pt   # score it on the Malay validation split
python train.py --config small --n-layer 6 --max-iters 8000          # override any hyperparameter
python train.py --config small --tokenizer bpe --out checkpoints/bpe # byte-pair encoding instead of characters
python train.py --config small --max-iters 5000 --lr-schedule cosine --out checkpoints/cosine   # warmup + cosine decay
python train.py --config small --lr-schedule cosine --warmup-iters 200 --min-lr 5e-5 --grad-clip 1.0
python train.py --config small --tie-weights --out checkpoints/tied     # one matrix for the embedding and output layer
python train.py --config small --weight-decay 0.1 --out checkpoints/wd  # decay the weight matrices, not biases or LayerNorm
python train.py --config small --weight-decay 0.1 --decay-all           # decay every parameter by 0.1, for comparison
python train.py --config small --pos-emb rope --out checkpoints/rope    # rotary position embeddings instead of a position table
python train.py --config small --pos-emb rope --n-kv-head 1 --out checkpoints/mqa   # one key/value head shared by all 4 query heads
python train.py --config small --pos-emb rope --n-kv-head 2 --paired-init   # start from the same weights and batches as a --paired-init baseline
python train.py --config small --pos-emb rope --lr-schedule cosine --weight-decay 0.2 --ema 0.99 0.999   # also save moving averages of the weights (ema-0.99.pt, ema-0.999.pt)
python sample.py --tokens 1000 --top-k 20 --num-samples 3
python sample.py --tokens 1000 --top-p 0.9                          # nucleus sampling: drop the unlikely tail at each step
python sample.py --tokens 5000 --kv-cache                             # key/value cache: 2-9x faster sampling on CPU
python evaluate.py checkpoints/ckpt.pt checkpoints/bpe/ckpt.pt       # bits per character on the validation split
python evaluate.py --by-context                                      # the same score split by how much context each prediction had
python evaluate.py checkpoints/ckpt.pt checkpoints/bpe/ckpt.pt --by-context chars   # context counted in characters, side by side
python train.py --config small --block-size 32 --batch-size 64 --out checkpoints/window/block32   # a 32-character window
python evaluate.py checkpoints/ckpt.pt checkpoints/window/block32/final.pt --window 32 --stride 1   # the same 32 characters of context for both
python evaluate.py --kv-cache checkpoints/ckpt.pt checkpoints/rope.pt   # score the text the way cached sampling reads it
python evaluate.py --by-class checkpoints/ckpt.pt checkpoints/rope.pt   # bits per character by kind of character, next to the bigram
python evaluate.py checkpoints/rope.pt --by-class --by-context   # kind of character crossed with context length
python evaluate.py checkpoints/rope.pt --by-class --window 16 --stride 1   # every prediction sees exactly 16 characters
python evaluate.py checkpoints/rope.pt --by-newline --window 32 --stride 1  # newlines by where they fall and by line length
python evaluate.py checkpoints/rope.pt --by-syllables --window 64 --stride 1  # line ends by syllables, against lines of the same length
python evaluate.py checkpoints/rope.pt --by-speech-line --window 64 --stride 1  # line ends by their place in the speech, verse and prose apart
python evaluate.py checkpoints/rope.pt checkpoints/ckpt.pt --swap-speaker   # first lines of speeches under prose and verse speakers' names
python seeds.py --seeds 1 2 3 --out checkpoints/seeds/cosine -- --config small --max-iters 5000 --lr-schedule cosine
python seeds.py --pick both --ckpts checkpoints/seeds/cosine/seed*/ckpt.pt   # best-estimated step against the last step
python seeds.py --kv-cache --ckpts checkpoints/rope/cosine/seed*/ckpt.pt  # score a sweep the way the demo writes
python seeds.py --jobs 2 --seeds 1337 1 --out checkpoints/rope/cosine -- --config small --pos-emb rope --lr-schedule cosine   # two seeds at once
python seeds.py --ckpts checkpoints/rope/wd02_cosine/seed*/ckpt.pt --baseline checkpoints/rope/cosine/seed*/ckpt.pt   # two recipes, seed by seed
python train.py --config small --no-full-eval                       # skip scoring the checkpoints on the whole validation split
python train.py --config full --device cuda --out checkpoints/full --resume   # carry on after a disconnect or crash
python train.py --config small --stop-at 2500 --out checkpoints/split         # stop half way, then rerun with --resume
```

`--tokenizer bpe` learns a byte-pair encoding from the training text (512 tokens by default, set with `--bpe-vocab-size`) and stores it in the checkpoint, so `sample.py` and `app.py` pick it up automatically. On Tiny Shakespeare, 512 BPE tokens cover 1.94 characters each on average, so a 64-token context sees about twice as much text. `web/tokenizer.js` has both tokenizers in JavaScript, giving exactly the same ids as `tokenizer.py`:

```js
// the state tokenizer.py saves: {type: "bpe", merges: [[a, b], ...]} or {type: "char", chars: [...]}
const tok = createTokenizer(state);
const ids = tok.encode("ROMEO:\nWhat light");  // same ids as the Python tokenizer
tok.decode(ids);                               // "ROMEO:\nWhat light"
const d = tok.decoder();                       // for text written one token at a time:
ids.map(id => d.push(id)).join("");            // holds back a character split across tokens
```

`--lr-schedule cosine` ramps the learning rate up linearly for `--warmup-iters` steps (100 by default), then follows half a cosine from `--learning-rate` down to `--min-lr` (a tenth of it by default) at the last step. `--grad-clip N` rescales all the gradients together whenever their combined norm is above N. Both are off by default, so the default command trains exactly as before. With either one on, the progress lines also show the learning rate and the average gradient norm, and the checkpoint records the settings (`lr_schedule`, `warmup_iters`, `grad_clip`, `learning_rate`).

`--weight-decay N` builds AdamW with two parameter groups: every parameter with two or more dimensions (the Linear weights and embedding tables) is decayed by N, and the 1-D ones (biases, LayerNorm gains and shifts) by 0. Without it the optimizer is exactly as before, one group with PyTorch's default of 0.01 on everything. The value is saved in the checkpoint as `weight_decay` (`None` for the default) and is one of the settings `--resume` checks. `--decay-all` (only together with `--weight-decay`) puts every parameter back in one group decayed by N, biases and LayerNorm included, so the amount of decay can be changed without changing which parameters get it; it is saved as `decay_all` and checked by `--resume` too.

`--tie-weights` sets `tie_weights` in the model config, so the checkpoint, `sample.py`, `evaluate.py`, `app.py` and `export_web.py` all rebuild the model tied. The checkpoint stores the shared matrix once, and the exported page leaves `lm_head.weight` out, because `web/engine.js` scores tokens with the embedding matrix when it is missing. Checkpoints saved before the option existed load untied, as they were trained.

`--n-kv-head N` sets `n_kv_head` in the model config: the attention layers make N heads of keys and values instead of one per query head, and query head h reads key/value head h // (n_head / N), so N has to divide the number of heads. The projection is still one `Linear`, now `(C + 2 x N x H, C)`, and the cache keeps `(B, N, t, H)` per layer. `None`, the default, means one per query head, so older checkpoints load and train exactly as before. `sample.py`, `evaluate.py`, `app.py` and `export_web.py` rebuild a grouped model from its checkpoint. In the browser, `web/engine.js` reads `n_kv_head` from the page's config (an ordinary model's export leaves it out, so every existing page is byte for byte what it was apart from the engine), works out each token's keys and values once per key/value head and caches only those, and points query head h at key/value head h / (n_head / N), rounded down, as `model.py` does. With one key/value head the page's cache is a quarter of the size, and the spec table says how many key/value heads are shared.

`--pos-emb rope` replaces the learned position table with rotary position embeddings (RoPE, from RoFormer). There is no position vector added to the input. Instead, inside every attention layer each head's queries and keys are split into pairs of numbers, and pair i of the token at position p is rotated by p x 10000^(-2i/H) radians: fast-turning pairs for nearby detail, slow ones for longer range. When a rotated query meets a rotated key, the two rotations combine into one rotation by the distance between them, so attention scores depend on how far apart two tokens are, not on where they sit in the window. The `small` model loses its 8,192-number position table (808,513 parameters instead of 816,705). The checkpoint records `pos_emb`, so `sample.py`, `evaluate.py`, `app.py` and `export_web.py` rebuild it, and checkpoints without it load with learned positions as before. In the browser, `web/engine.js` rotates each query and key once, by the token's position in the whole text, and caches keys already rotated. A query and a key then still meet at an angle set only by their distance apart, so the scores are the same as `model.py`'s (which rotates by place in the window), and when the window fills the page's writing session just drops its oldest key and value and slides on, like `sample.py --kv-cache`. The page's spec table says "rotary positions" for a RoPE model.

Because a cached key carries no fixed position, `sample.py --kv-cache` on a RoPE model slides its window one token at a time when it fills, instead of starting again from the newest half: every prediction sees a full window and no step costs more than one token. That isn't quite the same as rerunning the last 64 characters from scratch, because in layers after the first, cached keys and values were computed when their tokens could still see text that has since left the window. `evaluate.py --kv-cache` measures what each cache rule does to the score: it feeds the validation split through the cache one token at a time, so every token is predicted from exactly what cached sampling would have had in front of it (it takes a few minutes, and can't be combined with `--stride`, `--window`, `--by-context`, `--by-class`, `--by-newline`, `--by-syllables`, `--by-speech-line` or `--swap-speaker`).

`--top-p P` turns on nucleus sampling: at each step it ranks the tokens by probability and keeps the fewest most likely ones that together hold at least P, then samples from those, renormalised. Unlike `--top-k`, the number kept changes from step to step: in the middle of a word the model is often sure of the next character and only one or two survive, while at the start of a line many do. It applies after `--temperature` and `--top-k` (so it can be combined with both), `1.0` keeps everything and samples exactly as without it, and values outside (0, 1] are refused.

`evaluate.py` takes any number of checkpoints and prints a table with loss per token, bits per token and bits per character on the full validation split (the last 10% of the text). `--stride 32` uses overlapping windows so every token after the first window gets at least 32 tokens of context; this lowers the numbers a little and takes twice as long. `--by-context` adds a table per checkpoint with the loss for each bucket of context lengths (1, 2, 3-4, 5-8, ... up to the context window, counted in tokens), from exactly the same windows, so the buckets average back to the main number. `--by-context chars` counts the context in characters instead and gives each bucket's bits per character, so character and BPE models can be compared at the same amount of text; with more than one checkpoint it also prints their buckets side by side. A BPE token is credited with the characters that start inside it, so a token holding only the tail of a multi-byte character counts for none and the counts add up to the text exactly. `--window N` scores every checkpoint with windows of N tokens instead of its own `block_size` (N can't be more than the smallest `block_size`), and `--stride` then counts against N. Two checkpoints trained with different context windows get different amounts of context under the default scoring, so give them the same `--window` (with `--stride 1`, every prediction gets exactly N tokens) to compare the models rather than the scoring. `--by-class` adds a table per checkpoint with the bits per character for each kind of character predicted (word starts and letters inside words, lowercase and capital, spaces, newlines and punctuation), with each kind's share of the characters and of the bits, and then a table of every checkpoint side by side with the best bigram counted from the training text (add-one smoothing, as in `bigram.py --counts-only`). It uses the same windows as the main score, so it works with `--stride` and `--window` and its rows average back to the main number. It needs character-level checkpoints, because a BPE token often holds the end of one word, a space and the start of the next, so its bits can't be shared out between kinds of character. Give `--by-context` as well and it also prints, per checkpoint, a table with a row for each kind of character (and one for all of them) and a column for each bucket of context length, followed by the number of characters in every cell and the largest standard error in each row, so you can see which cells are too small to read much into. Each kind's cells average back to its `--by-class` row, and the "all" row is the `--by-context` table.

`--by-syllables` (character checkpoints only, from the same windows as the main score; use `--window 64 --stride 1` so every line start is in view, since only line ends whose start was in view are used) adds five tables per checkpoint about the newlines that end a line of a speech. Each newline is compared with the others on lines of the same length in characters that end the same way (the speech goes on, or it ends), and each row gives the count, average line length, bits per character and the average difference from those lines ("vs same"), with standard errors. The tables group the lines by syllables; by syllables with the number of words held fixed too; by words with syllables held fixed; and by syllables inside verse speeches only and prose speeches only (a speech is prose if one of its lines starts in lowercase).

`--by-speech-line` (character checkpoints only, from the same windows as the main score; use `--window 64 --stride 1` so every line start is in view) adds two tables per checkpoint about the newlines that end a line of a speech. The first groups them by the line's place in its speech (first line after the speaker's name, second, third, fourth, fifth or later, then all), verse and prose speeches apart, with each newline compared with every line end on a line of the same length in characters that ends the same way ("vs same", with its standard error). The second splits the prose line ends by whether the prediction could see a line of the same speech that starts in lowercase. Lines of the speech the validation split starts in the middle of have no known place and are left out of the rows.

`--swap-speaker` (character checkpoints only) adds a table per checkpoint about the first line of every speech whose speaker's name is in the validation split. It picks the 3 speakers of the training text with the highest share of prose speeches and the 3 with the lowest (40 or more speeches and names of at most 8 characters; ties go to the speaker with more speeches, then by name), rebuilds the text before each first line with each of their names in place of the real one, and predicts the line from the last `--window` characters up to its newline (the checkpoint's `block_size` by default). Each first line gets a window of its own, so `--stride` doesn't change this table, and a line is used only if every name, the real one included, fits in that window beside it. For verse and prose speeches apart, the rows give the bits on the newline and per character over the whole line under the real name and under each other name, the change from the real name with its standard error, and, last, the average under the prose speakers' names minus the average under the verse speakers'.

`--by-newline` (character checkpoints only, from the same windows as the main score, so it works with `--stride` and `--window`) adds two tables per checkpoint. The first splits the newlines into the one after a speaker's name, the end of a line when the speech goes on, the end of a speech and the blank line between speeches, with each kind's count, share of the newlines and of all the bits, mean line length, bits per character with its standard error, and the same bits split by whether the prediction could see back to the newline where its line began (the first line counts from the start of the text). Its "all newlines" row is the newline row of `--by-class`. The second groups the newlines that end a line of a speech by line length, 8 characters to a bucket, with the share of each bucket whose line start was in view, so scoring with two `--window` sizes shows what the same newlines do when their line start comes into view.

`seeds.py` passes everything after `--` to `train.py`, trains seed N into `<out>/seed<N>/` (with its log in `train_log.txt` there), then prints each run's best step, loss per token and bits per character, and the mean, sample standard deviation and range over the runs. A seed that finished (it has `final.pt`) is skipped, and a seed that was cut off part-way carries on from its `resume.pt`, with the rest of its log appended, so an interrupted sweep restarts with the same command. `--ckpts` adds checkpoints that are already trained, or summarises them without training anything. `train.py` now saves its `seed` in the checkpoint; older checkpoints show `?`. `--stride N` and `--kv-cache` change how every run is scored, like the same `evaluate.py` options; `--kv-cache` feeds the validation split through each model's key/value cache one token at a time, which for a rotary model is the sliding window the demo writes with, and takes a few minutes per run. `--jobs N` trains up to N seeds at the same time, each in its own `train.py` with the cores split between them (`OMP_NUM_THREADS`, or `--threads` to set it by hand). The small model can't keep two cores busy on its own: one rotary cosine run took 11.5 minutes on both cores, but two side by side with one thread each took 16.5 minutes together, so a pair of seeds finishes in 16.5 minutes instead of 23. Each line of output is tagged `[seed N]`, the log files are written untagged, the results table keeps the order the seeds were given, and a seed that fails lets the others finish before the sweep stops. With the same thread count, a seed trains exactly the same weights in parallel as on its own. `--baseline` takes the checkpoints of a second recipe, scores them exactly like the runs (same step, `--stride` or `--kv-cache`), pairs each run with the baseline run of the same seed (from the seed saved in each checkpoint), and prints every pair's difference plus their mean, standard deviation, standard error and how many seeds got better; a seed on only one side is named and left out, and old checkpoints without a saved seed are refused.

`train.py` writes two checkpoints: `ckpt.pt`, the step with the lowest estimated validation loss (the estimate is `eval_iters` random batches, so it is a little noisy), and `final.pt`, the weights after the last step. Both load anywhere a checkpoint does. When training ends, it scores both on the whole validation split, the same exact number `evaluate.py` gives, prints one line such as `full validation split (111,540 chars): last step 5000 2.305 bits/char (loss 1.5977) | picked step 4500 2.318 bits/char (loss 1.6067) | last - picked -0.013`, and saves the score in each file as `val_full`. `--no-full-eval` skips it. `seeds.py` scores the last steps (`final.pt`) by default; `--pick best` scores `ckpt.pt` instead, and `--pick both` scores both and prints, run by run, how much the picked step and the last step differ in bits per character. A run trained before `final.pt` existed has only `ckpt.pt`, so the default scores that and says so, and `--pick both` refuses it.

At every evaluation except the last, `train.py` also writes `resume.pt` to `--out`: the weights, AdamW's running averages, the state of the random number generators, the step it got to and the validation history so far. If a run is cut off, rerunning the same command with `--resume` carries on from the last evaluation instead of step 0. On a CPU the resumed run ends with exactly the same `ckpt.pt`, `final.pt`, full-split score and sample as a run that was never interrupted (on a GPU some kernels aren't bit-for-bit deterministic, so it is the same run but not always the same bits). A 2,000-step `small` run stopped at step 1,000 and resumed matched the one trained in one go bit for bit ([`results/resume_check.txt`](results/resume_check.txt)). `--resume` checks that the settings and the training text (by its SHA-256, so the file can move) are the ones the run started with, and lists any that differ instead of mixing two runs. With no `resume.pt` it starts from step 0, so the same command works for the first session and every one after it. `--stop-at N` stops at the first evaluation at or after step N, to split a long run across sessions. `resume.pt` is deleted when the last step is trained; it is about three times the size of a checkpoint (9.9 MB for the `small` model, 130 MB for `full`) and is written to a temporary file first, so a cut-off mid-save leaves the previous one intact.

To train the full model on a free GPU, open [`train_colab.ipynb`](train_colab.ipynb) in Google Colab, switch the runtime to a T4 GPU, and run every cell. The notebook saves to Google Drive and trains with `--resume`, so if the session disconnects, running the cells again picks up from the last evaluation (every 500 steps).

### Web app and browser demo

```bash
pip install gradio
python app.py                       # Gradio app at http://127.0.0.1:7860
python app.py --ckpt checkpoints/bpe/ckpt.pt   # the app with a BPE model (or set GPT_CKPT)

python export_web.py                # rebuild docs/index.html from checkpoints/rope.pt
python export_web.py --ckpt checkpoints/ckpt.pt --out docs/learned.html   # the learned-position model's page
python export_web.py --ckpt checkpoints/bpe/ckpt.pt --out docs/bpe.html   # the same page for a BPE model
python export_web.py --ckpt checkpoints/mqa/final.pt --out mqa.html   # a grouped-query (here multi-query) model's page
python export_web.py --page malay --ckpt checkpoints/malay_bpe/ckpt.pt --out docs/malay.html   # in Bahasa Melayu
```

The app rebuilds whichever tokenizer the checkpoint was trained with. The length slider counts characters for both, so a BPE model gets there in about half as many steps, and generated tokens go through a streaming decoder (`tokenizer.decoder()`), so a character whose bytes are split across two tokens only appears once it is complete. The character model drops prompt characters it doesn't know; the BPE model reads raw bytes and keeps the prompt as typed.

Both have a top-p slider next to temperature. It starts at 1.0, which is off, so they sample exactly as before unless it is moved. In the browser demo the guesses panel then shows the odds the page really samples from: guesses outside the nucleus are marked `cut` and the rest are renormalised, so dragging the slider shows how many characters survive at that step (after `What say` at top-p 0.8, only a space, `s` and `,` are left). `web/engine.js` keeps exactly the tokens `top_p_filter` keeps, checked against it on random logits.

The exporter stores the checkpoint's tokenizer in the page next to the weights, and `web/engine.js` rebuilds it with `web/tokenizer.js`, so character and BPE checkpoints both run in the browser. The page labels guesses and attention cells with each token's text (` the` shows as `·the`) and writes generated tokens through a streaming decoder, so a character split across two byte-level tokens never shows up as U+FFFD.

The page's wording and spec table come from the checkpoint too (`page_text` in `export_web.py`). A BPE page talks about tokens instead of characters, gives its context window in characters as well as tokens, and shows its bits per character, measured on the validation split when it exports (`--data` points at the training text). Its attention strip flows like text, so a long token such as `·Gloucester` gets a wide cell instead of being cut off. The training row is built from what `train.py` saves (steps, minutes and hardware), or set it with `--training "5,000 steps, 10 min, 2-core CPU"`.

`--page` picks the page's language and wording, which live in `wording.py`: `shakespeare` (the default, English) or `malay` (Bahasa Melayu). Every word on the page comes from there, including what the page's script shows while it runs (status messages, "newline" and "space" in the guesses panel, the sampling settings), so the template itself has no English in it. A page also sets its own example openings, its default prompt and training text, and where the sample shown on load ends: a play ends on a complete speech, prose on a complete sentence at the end of its first article. The Malay openings never end in a space, because BPE tokens carry their leading space (` sebuah`) and a trailing one leaves the model starting mid-word.

[`docs/malay.html`](docs/malay.html) runs the Malay Wikipedia BPE model (512 tokens, 931,584 parameters, 2.122 bits per character), with every label, button, status and explanation in Bahasa Melayu and a CC BY-SA credit for the Wikipedia text. Its checkpoint isn't in git either; to rebuild it, run `python prepare_malay.py`, then `python train.py --config small --data data/malay.txt --tokenizer bpe --max-iters 5000 --eval-interval 500 --out checkpoints/malay_bpe`, then the export command above with `--training "5,000 steps, 13 min, 2-core CPU"`.

[`docs/bpe.html`](docs/bpe.html) is the BPE model from the comparison above (512 tokens, 931,584 parameters), built this way. Its checkpoint isn't in git, so to rebuild it, train it first with `python train.py --config small --tokenizer bpe --max-iters 5000 --eval-interval 500 --out checkpoints/bpe`.

The main page, [`docs/index.html`](docs/index.html), runs the rotary-position model (`checkpoints/rope.pt`, 808,513 parameters, no position table). It was trained with `python train.py --config small --pos-emb rope --lr-schedule cosine --weight-decay 0.2 --max-iters 5000 --eval-interval 500` (11.9 minutes on the 2-core CPU), the same 5,000 steps as the learned model before it, with seed 1337. Its writing session slides one character at a time once the window is full, so every guess sees the last 64 characters, where the learned model's page drops back to the newest 32 every 32 characters. Scored the way each page actually writes (`evaluate.py --kv-cache`), it is 0.110 bits per character better, 2.162 against 2.272, and 0.105 better on the default score (2.222 against 2.327). Both are in [`results/train_log_rope_wd02_main.txt`](results/train_log_rope_wd02_main.txt); the rotary models the page ran before scored 2.178 and 2.237 without weight decay 0.2 ([`results/train_log_rope_cosine.txt`](results/train_log_rope_cosine.txt)) and 2.198 and 2.263 at a constant learning rate ([`results/rope_demo_eval.txt`](results/rope_demo_eval.txt)). The learned-position model's page is still there as [`docs/learned.html`](docs/learned.html), byte for byte the old main page, and [`docs/rope.html`](docs/rope.html), where the rotary model ran before it took over, now just sends visitors to the main page.

Checkpoints saved before the attention heads were batched (one key/query/value layer per head) still load: `GPT.load_state_dict` converts them to the fused layout, and `web/engine.js` accepts either layout.

`--kv-cache` keeps each token's attention keys and values instead of rerunning the whole context window for every new token, so a step costs one position of compute. On a 2-core CPU, sampling 1,000 tokens went from 1.70 to 0.78 ms per token for the small model (2.2x) and from 28.9 to 3.2 ms for the `full` architecture (9.2x, random weights, since no full checkpoint is trained yet). The samples are exactly the same until the context window fills. After that, a learned-position model (`--ckpt checkpoints/ckpt.pt`) can't slide the cache along with the text, because its position embeddings are absolute, so it starts again from the newest half of the window, the same rule the browser engine uses (the default rotary model slides instead; see [Rotary position embeddings](#rotary-position-embeddings)). The model then sees 32 to 64 characters instead of always 64; on the validation split that scores 2.272 bits per character against 2.281 for the full sliding window, so the shorter context costs nothing on that model.

`docs/index.html`, `docs/learned.html`, `docs/bpe.html` and `docs/malay.html` are single static files with the weights embedded, so they can be opened locally or served with GitHub Pages.

### Tests

```bash
pip install pytest
python -m pytest tests
```

The tests check that the bigram baseline's counted table is the normalised pair counts (and beats any other table, trained or random, on the text it was counted from), that its scoring skips the first character like `evaluate.py` and gives log2(65) bits for a uniform table, that the counted baseline's full-split numbers match this README, that the batched attention gives the same outputs as the original per-head version, that `evaluate.py` scores every validation token exactly once (and matches a one-token-at-a-time reference), that its loss by context length adds up to the total and puts every target under the context it really had (checked one forward pass per target, for back-to-back windows and for `--stride 1`), that `--by-class --by-context` puts each target in the cell for its own kind of character and context length (with the right count and standard error) and its cells add back up to both tables on their own, that `--by-newline` labels every newline by where it falls (a name only after a blank line, so a line of verse ending in a colon stays verse), knows exactly when a prediction could see back to its line's start (checked against the text itself), puts every line end in the bucket for its line length, adds back up to the newline row of `--by-class`, refuses BPE checkpoints and `--kv-cache` with a clear message, and gives the README's numbers, that `--by-syllables` counts syllables the way a hand count does (with its known misses pinned), gives exactly zero against lines of the same length when the bits only depend on length and kind of end, finds a planted ten-syllable effect, holds words fixed when asked, tells prose speeches from verse, leaves out lines whose start was out of view, refuses BPE checkpoints and `--kv-cache`, and gives the README's numbers, that `--by-speech-line` numbers each line by its place in the speech (restarting at every name, and none for a speech whose name isn't in the text), gives exactly zero when the bits only depend on length and kind of end, finds a planted first-line prose effect, sees the lowercase-line clue exactly when it is in the context text, adds back up over the clue split, refuses BPE checkpoints and `--kv-cache`, and gives the README's numbers, that `--swap-speaker` counts each speaker's prose speeches by the same rule as `prose_speeches`, picks the most prose-heavy and most verse-heavy speakers within its limits on speeches and name length (Clown, POMPEY and LUCIO against WARWICK, YORK and HASTINGS on Tiny Shakespeare), scores every first line under every name exactly as a forward pass over the rebuilt text does (with the real name swapped in giving the same bits), leaves out lines a name won't fit beside, finds a planted speaker effect, refuses BPE checkpoints, `--kv-cache` and bad names, and gives the README's numbers, that `--by-class` labels word starts, letters inside words (across an apostrophe like "I'll" but not "'tis"), capitals, spaces, newlines and punctuation correctly, charges each target's bits to its own kind of character, adds back up to the overall score (and, for the counted bigram, to `bigram.py`'s), refuses BPE checkpoints and `--kv-cache` with a clear message, and gives the README's numbers, with both GPTs beating the bigram on every kind of character, that counting that context in characters changes nothing for the character model and, for BPE, matches decoding each target's context by hand and adds back up to the overall bits per character, that `--window` caps every target's context (checked one forward pass per target) and scores exactly like the same weights with a shorter position table, that the learning-rate schedule warms up, decays to its floor and stays constant when it is off (and that `train.py` runs end to end with it and gradient clipping), that tied weights are one tensor that gets the sum of both gradients, stay tied through an optimizer step and a save and load, and run the same in the browser engine, that grouped-query attention without grouping builds the same weights and outputs as before, gives exactly what plain attention gives when each group's keys and values are copied to its query heads by hand (for learned and rotary positions), caches only the shared heads, matches a full forward pass step by step through the cache, refuses head counts that don't divide the query heads, and is saved and reloaded by `train.py --n-kv-head`, that paired init depends only on the seed (not on the global generator), keeps the ordinary distribution (normal weights with std 0.02, zero biases, LayerNorm at ones) with every head a fresh draw, gives a grouped model exactly the baseline's weights apart from the projection's missing key/value rows (its key/value head g being the baseline's head g x group, for learned and rotary positions and 1 or 2 key/value heads), draws a tied matrix once as the embedding, and that `train.py --paired-init` starts from exactly those weights, draws the same batches and generator states for a grouped run as for the baseline (which the ordinary init doesn't) and records the flag in its checkpoints and resume settings, that the browser engine runs grouped models (1, 2 or 4 key/value heads, learned or rotary positions, character or BPE) with the same logits as PyTorch and the same probabilities as its cache at every step of a writing session, refuses a head count or a projection that doesn't fit, and that `export_web.py` exports one with `n_kv_head` set and names the shared heads in the spec table only when there are fewer than the query heads, that `--weight-decay` shrinks only the weight matrices and `--decay-all` every parameter (with `--weight-decay 0.01 --decay-all` training step for step like the default optimizer), that the same seed trains exactly the same weights (and another seed doesn't) and `seeds.py` trains, scores and resumes a sweep (with `--jobs 2`, the same weights as one seed after the other, tagged output, untagged logs, and the other seed finishing when one fails), that `seeds.py --baseline` pairs two recipes by seed whatever order they are given in (naming seeds with no partner, refusing checkpoints with no saved seed or a seed given twice), scores the baseline the same way as the runs, gives exactly zero for a recipe against itself, and that the same seed starts two recipes from the same weights, that `train.py` keeps both the best-estimated step and the last step and `seeds.py --pick both` compares them, that the full-split score `train.py` saves in each checkpoint is exactly what `evaluate.py` gives (and that scoring it doesn't change the sample written afterwards), that `seeds.py` scores the last step by default, that a run stopped part-way and continued with `--resume` ends with exactly the same checkpoints, history, score and sample as an uninterrupted one (for the default recipe, warmup + cosine with clipping, and BPE with tied weights), that `--resume` refuses different settings or a different text and starts from step 0 when there is nothing to resume, that `seeds.py` carries on a seed that was cut off instead of skipping it, that `seeds.py --kv-cache` gives exactly `evaluate.py`'s cached score for every run, that `checkpoints/ckpt.pt` still loads, that `prepare_malay.py` keeps only the prose of an article (stopping at every end section, with ASCII punctuation and no empty template brackets), interleaves pages without ever passing the target length, asks the API for the right rows and retries, and writes a text `train.py` can use (without touching the network), that top-p keeps exactly the fewest most likely tokens reaching `top_p` (whatever the token order, row by row, always including the top one), that `generate()` with top-p only ever picks tokens from that step's nucleus, at their renormalised rates, and samples exactly as before with `top_p=1.0`, that the key/value cache gives the same logits as a full forward pass (and the same window rule, step by step, as the browser engine), that rotary embeddings keep every vector's length, turn each pair at its own frequency (checked against complex multiplication) and make scores depend only on the distance between query and key, that a RoPE model has no position table, is causal and still tells word order apart, that its sliding cache gives, step by step, exactly the logits of banded sliding-window attention over the whole text with one ordinary forward pass, that `evaluate.py --kv-cache` scores what cached sampling sees for both kinds of position (and the ordinary score while the text fits in one window), that learned positions still build the same starting weights and keep the half-window rule, that `train.py --pos-emb rope` trains, saves and samples one, that the browser engine runs a RoPE model with the same logits as PyTorch (character and BPE), slides its writing session through 600 tokens with the same probabilities as the PyTorch sliding cache at every step while its attention view always shows the last full window, that `export_web.py` exports one with `pos_emb` set and no position table, and that the main page `docs/index.html` is the committed rotary model, built from today's engine and script, and runs its own float16 weights with the same logits as PyTorch, sliding its writing session past the first window with the same probabilities as the PyTorch cache (while `docs/rope.html` only redirects to it), that `sample.py`, `app.py` and `export_web.py` default to `checkpoints/rope.pt`, trained with warmup + cosine decay and weight decay 0.2 on its matrices only (which left the matrices smaller and the LayerNorm gains above 1), whose saved full-split score is exactly what `evaluate.py` gives and beats the learned checkpoint's, that the browser engine's top-p keeps exactly the tokens `top_p_filter` keeps, only ever picks from them, and with top-p off draws exactly as before (and that the app passes its slider through to `generate()`), that the JavaScript engine matches PyTorch for both weight layouts and both tokenizers (including encoding prompts and streaming text back), that `export_web.py` builds a page from a BPE checkpoint that talks about tokens (and rebuilds `docs/index.html` from `checkpoints/rope.pt` and `docs/learned.html` from `checkpoints/ckpt.pt` byte for byte, with the character wording unchanged), that the Malay page fills every placeholder and every string the page's script reads, has no English left where a visitor can read it, escapes the prompt, ends its sample on a full sentence and is built from today's engine and script, and that the JavaScript tokenizers give the same chunks, ids and decoded text as the Python ones, on the whole of Tiny Shakespeare and on awkward Unicode (the JavaScript tests need Node.js and are skipped without it).

## How it works

```
characters -> token embedding + position embedding   (the main model, trained with --pos-emb rope, has no
                                                         position embedding here: queries and keys are rotated
                                                         by position inside attention instead)
           -> 4 x [ LayerNorm -> masked multi-head self-attention -> + residual
                    LayerNorm -> feed-forward (128 -> 512 -> 128)  -> + residual ]
           -> LayerNorm -> linear -> scores for the 65 possible next characters
```

| Component | File | Role |
|---|---|---|
| `count_table`, `score` | `bigram.py` | The baseline: counts how often each character follows each other one in the training text (plus add-alpha smoothing) to get the best possible bigram table, and scores any bigram table, counted or trained, on every character of the validation split |
| `CharTokenizer` | `tokenizer.py` | Maps each of the 65 characters to an integer and back |
| `BPETokenizer` | `tokenizer.py` | Byte-level byte-pair encoding written from scratch: starts from the 256 bytes and repeatedly merges the most frequent adjacent pair into a new token, never across word boundaries |
| `decoder()` | `tokenizer.py` | Streams generated ids as text: holds back the bytes of an unfinished multi-byte character, so text written token by token never shows a broken character; joined, its output is exactly `decode(ids)` |
| `split_text` | `data.py` | First 90% of the characters for training, last 10% for validation, split before tokenizing so every tokenizer is validated on the same text |
| `clean_article`, `build_corpus` | `prepare_malay.py` | Turns Malay Wikipedia into training text: keeps the prose paragraphs of each article (ASCII punctuation, no empty template brackets, nothing after "Rujukan"), drops stubs, then takes the first article of every page, the second of every page and so on, stopping before the target length |
| `get_batch` | `data.py` | Samples random 64-character chunks; targets are the inputs shifted by one |
| `decay_groups`, `make_optimizer` | `train.py` | Builds AdamW: by default one group with PyTorch's 0.01 decay on everything; with `--weight-decay N`, the 2-D weight matrices decayed by N and the biases and LayerNorm parameters not decayed (a tied matrix is listed once), or with `--decay-all` every parameter decayed by N |
| `paired_init_` | `model.py` | Paired starting weights (`train.py --paired-init`): re-draws every Linear and Embedding weight from a generator seeded by the run's seed and the weight's name (SHA-256, so it is the same in every process), and the attention projection one head at a time, so models of different shapes share every weight they have in common; key/value head g of a grouped model is drawn as head g x group. `train.py` then reseeds, so paired runs also draw the same batches and dropout masks |
| `get_lr` | `train.py` | The learning rate for each step: constant, or a linear warmup followed by a cosine decay to a tenth of the peak; the training loop can also clip the gradient norm before each AdamW step |
| `MultiHeadAttention` | `model.py` | Causal self-attention with four 32-wide heads computed together: one `Linear(C, 3C)` makes every head's queries, keys and values (with `n_kv_head` set, fewer key and value heads, each repeated for the query heads that share it), the heads become a batch axis, queries and keys score every earlier character (scaled by 1/sqrt(head_size)), a lower-triangular mask hides the future, softmax weights the values, and the heads are concatenated and projected |
| `rope_tables`, `apply_rope` | `model.py` | Rotary position embeddings (`--pos-emb rope`): the cos and sin of every pair's angle for each window position, and the rotation of each head's queries and keys by them, so a query and a key score by their distance apart; attention rotates queries at their window positions and every key, cached or new, at its own |
| `FeedForward` | `model.py` | Per-character MLP with a 4x expansion and ReLU |
| `Block` | `model.py` | Attention then feed-forward, each with pre-LayerNorm and a residual connection |
| `GPT` | `model.py` | Embeddings, four blocks, output head, and `generate()` with temperature, top-k and top-p sampling; with `tie_weights` the output head reuses the token embedding matrix, so each token's input vector is also the direction that predicts it |
| `top_p_filter` | `model.py` | Nucleus sampling: sorts each row's probabilities, keeps a token if the tokens ranked above it hold less than `top_p`, and sets the rest to -inf in the original order, so the most likely token is always kept and the number kept follows the model's confidence |
| `KVCache`, `next_logits` | `model.py` | Keeps every layer's keys and values for the tokens already in the window, so `generate(use_cache=True)` feeds one new token per step; when the window is full it rebuilds the cache from the newest half, like the browser engine, or for a RoPE model (whose keys are cached unrotated) drops the oldest position and slides |
| `cached_nll` | `evaluate.py` | Scores the validation split one token at a time through `next_logits` (`--kv-cache`), so each token is predicted from exactly the context cached sampling would give it |
| `total_nll`, `evaluate_text` | `evaluate.py` | Slides the context window over the whole validation split, adds up -log p of every token once, and divides by the number of characters to get bits per character |
| `nll_by_context`, `loss_by_context` | `evaluate.py` | The same windows, but each target's -log p is added to a slot for how many tokens it could see (position p in a window sees p+1), then grouped into power-of-two buckets, to show how much of the context window the model uses |
| `check_window` | `evaluate.py` | Caps the window every scoring function reads at N tokens (`--window N`); a model trained with a longer `block_size` read through a shorter window gives exactly the scores of the same weights with a shorter position table, so checkpoints trained with different windows can be scored with the same context |
| `char_classes`, `class_rows`, `loss_by_char_class` | `evaluate.py` | Labels every validation character as a word start or a letter inside a word (lowercase or capital), a space, a newline or punctuation, then adds each target's -log p to its label's total, so the score splits into where the model's surprise goes (`--by-class`); `bigram_by_char_class` does the same for the counted bigram, as the one-character-of-context reference |
| `class_context_rows`, `loss_by_class_and_context` | `evaluate.py` | Puts every target's -log p in a cell for its kind of character and its bucket of context length, with the cell's standard error (`--by-class --by-context`), to show which kinds of character the far end of the window helps |
| `newline_kinds`, `newline_rows`, `line_end_rows`, `loss_by_newline` | `evaluate.py` | Labels every newline as the one after a speaker's name, the end of a line in a speech that goes on, the end of a speech or a blank line, and finds where its line began; then gives each kind's bits per character, split by whether the context reached back to the line's start (`--by-newline`), and the line-ending newlines' bits by line length, to show how the model decides where a line of verse ends |
| `word_syllables`, `prose_speeches`, `line_feature_rows`, `loss_by_syllables` | `evaluate.py` | Counts each line's syllables from its spelling (runs of vowels, silent "e", "-ed" and "-es", vowel pairs spoken as two) and marks prose speeches (a line starting in lowercase); then compares each line-ending newline's bits with lines of the same length in characters and kind of end, grouped by syllables or words (`--by-syllables`), to test whether the model counts syllables or characters |
| `speech_line_positions`, `speech_line_rows`, `loss_by_speech_line` | `evaluate.py` | Numbers each line-ending newline by its line's place in the speech and finds the latest line of the speech that starts in lowercase; then compares each newline's bits with lines of the same length and kind of end, by place in the speech, for verse and prose apart and for prose by whether a lowercase line start was in view (`--by-speech-line`), to show how soon the model treats a speech as prose |
| `speaker_prose_shares`, `pick_swap_speakers`, `first_lines`, `speaker_swap_bits`, `speaker_swap_rows`, `loss_by_speaker_swap` | `evaluate.py` | Counts each training speaker's prose speeches and picks the 3 most prose-heavy and 3 most verse-heavy; then re-scores the first line of every validation speech with each of their names in place of the real one, the rest of the 64-character window unchanged, and compares the bits line by line (`--swap-speaker`), to test whether the model knows who tends to speak in prose |
| `per_target_nll`, `token_char_counts`, `loss_by_char_context` | `evaluate.py` | Keeps each target's -log p and token context, turns token context into characters with a running total of the characters each token adds, and buckets by characters, so character and BPE models line up |
| `train_seed`, `spread` | `seeds.py` | Trains the same settings once per seed and reports the mean, sample standard deviation and range of bits per character, so a difference between two recipes can be checked against run-to-run noise (scored in windows, or through the key/value cache with `--kv-cache`) |
| `train_seeds`, `threads_per_job` | `seeds.py` | Runs up to `--jobs` seeds at once as separate `train.py` processes, splitting the CPU cores between them and tagging each line of output with its seed, so a two-seed sweep on a 2-core CPU takes the time of one run on one core instead of two runs on two |
| `ema_beta`, `update_ema`, `ema_validation` | `train.py` | Exponential moving averages of the weights (`--ema DECAY ...`): after every AdamW step each averaged copy of the model moves towards the new weights by (1 - beta), with beta = d(1 - d^(n-1)) / (1 - d^n) at step n, which is the bias-corrected average of every step so far, each older step weighted d times less. At the end each average is saved as `ema-DECAY.pt`, estimated on the same batches as the last step and scored on the full validation split. It is arithmetic only, so the run itself, `final.pt` and the sample don't change |
| `full_validation` | `train.py` | After the last step, scores `final.pt` and `ckpt.pt` on every token of the validation split with `evaluate_text`, prints both and their difference, and saves the score in each checkpoint, so every training log ends with an exact number instead of a 50-batch estimate |
| `against` | `seeds.py` | Pairs each run of one recipe with the run of another recipe trained with the same seed (`--baseline`) and reports the difference per seed, its mean, spread and standard error, and how many seeds it was better on, so "is the new recipe better?" gets one number with its uncertainty instead of two means to eyeball |
| `save_checkpoint`, `compare` | `train.py`, `seeds.py` | Training keeps both the step with the best estimated validation loss (`ckpt.pt`) and the last step (`final.pt`); `compare` scores the two on the full validation split and reports the difference per run, so a noisy pick can be seen instead of hidden in the results |
| `save_resume_state`, `--resume` | `train.py` | At each evaluation, saves the weights, the AdamW state, the random generators and the step to `resume.pt`; `--resume` loads them back, checks the settings and text match, skips the evaluation it already did and carries on, so the batches and dropout masks continue exactly where they stopped |
| `write` | `app.py` | The Gradio app's loop: samples one token at a time from any checkpoint, with temperature and optional top-p, and streams the text to the page until the requested number of characters is written |
| Browser engine | `web/engine.js` | The same forward pass in JavaScript, with a key/value cache; builds the checkpoint's tokenizer from the state the page embeds. For a RoPE checkpoint it rotates each query and key by its position in the text (`ropeAngles`, `rotate`) and slides the cache one token at a time once the window is full. For a grouped-query checkpoint it caches `n_kv_head` heads and query head h reads head h / (n_head / n_kv_head) |
| `nucleusMask` | `web/engine.js` | Top-p for the browser: ranks the probabilities (ties by id), keeps a token while the ones above it hold less than `topP`, the same rule as `top_p_filter`; `pick()` and `probs()` take it as an extra argument, and with top-p at 1 the draws are exactly what they were before |
| `page_text` | `export_web.py` | Measures the checkpoint for the demo page (characters or tokens, context in characters, parameters, training run, loss and bits per character) and hands the numbers to the chosen page's wording |
| `PAGES`, `shakespeare`, `malay` | `wording.py` | One set of words per page and language: turns those numbers into every placeholder in `web/template.html` and the strings the page's script shows, and sets the page's openings, default prompt, training text and where its sample on load ends |
| Browser tokenizers | `web/tokenizer.js` | Both tokenizers in JavaScript, built from the state a checkpoint saves; the chunk pattern spells out Python's whitespace set so the ids match exactly |

### Hyperparameters

| | `small` (trained) | `full` |
|---|---|---|
| Layers / heads | 4 / 4 | 6 / 6 |
| Embedding size | 128 | 384 |
| Context length | 64 | 256 |
| Batch size | 32 | 64 |
| Dropout | 0.1 | 0.2 |
| Learning rate (AdamW) | 1e-3 | 3e-4 |
| Schedule | constant by default; the committed main model uses `--lr-schedule cosine` | constant |
| Weight decay (AdamW) | 0.01 on every parameter by default; the committed main model uses `--weight-decay 0.2` (matrices only; add `--decay-all` for every parameter) | 0.01 on every parameter |
| Embedding and output weights | separate (`--tie-weights` optional) | separate |
| Positions | learned table by default; the committed main model uses `--pos-emb rope` | learned table |
| Key/value heads | one per query head by default (`--n-kv-head` optional) | one per query head |
| Steps | 5,000 | 5,000 |

## Limitations

This is a character-level model trained on 1 MB of text, so it imitates the surface of Shakespeare rather than understanding it.

- It continues text; it cannot answer questions or follow instructions. A question is treated as the start of a script.
- It sees only the last 64 characters, so it loses track of speakers and topics after about a line.
- Its vocabulary is the 65 characters in the dataset. Most digits, symbols and emoji are unknown.

Models like ChatGPT use the same core architecture at a far larger scale, with subword tokens and further training on conversations and human feedback.

## Project structure

```
gpt-from-scratch/
├── model.py              GPT architecture, key/value cache, optional weight tying, rotary position embeddings, grouped-query attention and paired starting weights
├── tokenizer.py          character-level and BPE tokenizers
├── data.py               dataset download, batching, device selection
├── prepare_malay.py      builds a Malay training text from Malay Wikipedia
├── bigram.py             bigram baseline, trained and counted, scored on the full validation split
├── train.py              training loop, learning-rate schedule, weight-decay groups, weight averages (EMA), evaluation, checkpointing, resuming, full-split score at the end
├── sample.py             text generation from a checkpoint (temperature, top-k, top-p, optional key/value cache)
├── evaluate.py           bits per character on the full validation split, overall, by context length, by kind of character (and both crossed), by kind of newline and line length, by syllables per line, by line of speech for verse and prose, with the speaker's name swapped, through a shorter window or through the key/value cache
├── seeds.py              trains one recipe with several seeds, reports the spread, compares recipes seed by seed
├── app.py                Gradio web app for character or BPE checkpoints (local or Hugging Face Spaces)
├── export_web.py         builds the browser demo from a checkpoint
├── wording.py            the demo page's words, in English (Shakespeare) or Bahasa Melayu (Malay Wikipedia)
├── web/
│   ├── engine.js         forward pass and sampling (temperature, top-k, top-p) in JavaScript, with rotary positions and grouped-query attention
│   ├── tokenizer.js      character and BPE tokenizers in JavaScript
│   └── template.html     browser demo page
├── docs/
│   ├── index.html        built browser demo (static, weights embedded), running checkpoints/rope.pt
│   ├── learned.html      the same demo running the learned-position model (checkpoints/ckpt.pt)
│   ├── bpe.html          the same demo running the BPE model
│   ├── rope.html         redirects to index.html, which now runs the rotary model
│   ├── malay.html        the demo in Bahasa Melayu, running the Malay Wikipedia BPE model
│   └── DEVLOG.md         what changed and why, build by build
├── tests/                pytest tests for the model, tokenizers, checkpoint loading, the app and the JS engine
├── checkpoints/
│   ├── rope.pt           trained small model with rotary positions, warmup + cosine decay and weight decay 0.2, the default everywhere
│   └── ckpt.pt           the learned-position model it replaced, the baseline for the comparisons
│                         (training also writes final.pt, the last step, ema-DECAY.pt with --ema, and resume.pt while it runs; they stay out of git)
├── results/              training logs and a full sample
├── assets/               screenshots
├── train_colab.ipynb     GPU training on Google Colab
└── requirements.txt
```

## Next steps

- [ ] Train the `full` configuration on a GPU and add the result
  - [x] Resume an interrupted run exactly (`train.py --resume`, `--stop-at`), with the Colab notebook saving to Google Drive, since free Colab sessions disconnect
  - [ ] Run it on a Colab T4 and add the result to the table
- [x] Batch all attention heads into one matrix multiply
- [x] Replace the character tokenizer with BPE
  - [x] Byte-level BPE tokenizer written from scratch, usable with `train.py --tokenizer bpe`
  - [x] Train a BPE model and compare it with the character model in bits per character (2.18 vs 2.33)
  - [x] Port the BPE tokenizer to the browser demo
    - [x] BPE and character tokenizers in JavaScript (`web/tokenizer.js`), matching Python id for id
    - [x] Export a BPE checkpoint to the page and show tokens instead of characters in the demo
      - [x] `export_web.py` and `web/engine.js` accept BPE checkpoints; the page labels tokens and streams multi-byte characters correctly
      - [x] Publish a BPE page (`docs/bpe.html`), with wording and an attention strip sized for multi-character tokens
  - [x] Run BPE checkpoints in the Gradio app (`app.py --ckpt`, with a streaming decoder for split characters)
- [x] Train on a different dataset, such as Malay text
  - [x] Build a Malay text from Malay Wikipedia (`prepare_malay.py`) and train character and BPE models on it (2.240 vs 2.124 bits per character; BPE covers 2.15 Malay characters per token)
  - [x] Put the Malay BPE model in the browser demo, with Malay wording on the page (`docs/malay.html`, `export_web.py --page malay`)
- [x] Key/value cache for `generate()` in PyTorch (`sample.py --kv-cache`)
- [x] Rotary position embeddings (RoPE)
  - [x] `train.py --pos-emb rope` in PyTorch, with a key/value cache that slides one token at a time (2.274 vs 2.312 bits per character over 2 seeds, 2.210 vs 2.276 with a full window for every prediction)
  - [x] Rotate queries and keys in `web/engine.js` so a RoPE checkpoint can run in the browser demo, with the writing session sliding instead of restarting (`export_web.py` now takes RoPE checkpoints)
  - [x] Publish a RoPE model as its own demo page (`docs/rope.html`; 2.198 vs 2.272 bits per character scored the way each page writes, through its cache)
  - [x] Make it the main model: committed as `checkpoints/rope.pt`, the default for `sample.py`, `app.py` and `docs/index.html`, with the learned one kept as `checkpoints/ckpt.pt` and `docs/learned.html`
  - [x] Train it with warmup + cosine decay over 2 seeds (`seeds.py --kv-cache` for the cached score; 2.236 vs 2.274 bits per character on average, 2.176 vs 2.211 through the cache, about the same gain the schedule gave the learned model)
  - [x] Make the warmup + cosine model the main checkpoint and rebuild the demo from it (2.178 vs 2.198 bits per character through the cache, the way the page writes)
- [x] Nucleus (top-p) sampling (`sample.py --top-p`; at 0.9 it keeps 6.3 of 65 characters on average, and trades real words for variety about like temperature 0.8)
  - [x] Top-p slider in the browser demo and the Gradio app, off by default, with cut guesses marked in the demo's guesses panel
- [x] Learning-rate warmup, cosine decay and gradient clipping (`train.py --lr-schedule cosine --grad-clip`; 2.273 vs 2.341 bits per character)
- [x] Weight tying between the embedding and output layer (`train.py --tie-weights`; no gain at this size: 2.283 vs 2.273 bits per character)
  - [x] Check it again on the main recipe, rotary + warmup and cosine, over 2 seeds (still no gain: 2.183 vs 2.176 bits per character through the cache, with one seed better and one worse)
- [x] AdamW weight decay on the weight matrices only, with biases and LayerNorm left alone (`train.py --weight-decay`; 0.1 on the main recipe: 2.167 vs 2.176 bits per character through the cache over 2 seeds, better on both but within the noise)
  - [x] Separate the amount of decay from which parameters get it (`--decay-all`; on seed 1337, 0.1 on everything gets about a third of the gain and 0.01 on matrices only almost none, so it takes both)
  - [x] Repeat the split on seed 1 (it's the amount: 0.1 on everything matches 0.1 on matrices only there, and over both seeds leaving biases and LayerNorm out adds only 0.003-0.004 bits per character)
  - [x] Try 0.2 on matrices only over 2 seeds (`seeds.py --jobs 2`; 2.164 vs 2.176 bits per character through the cache, the best so far, but only 0.003 past 0.1)
  - [x] Decide whether 0.2 earns a new main checkpoint (yes: a third seed and `seeds.py --baseline` show it better on all 3 seeds, 2.163 vs 2.176 bits per character through the cache, 5-8 standard errors from zero)
  - [x] Retrain `checkpoints/rope.pt` with `--weight-decay 0.2` and rebuild the demo from it (2.162 vs 2.178 bits per character through the cache, the way the page writes)
- [x] Score the bigram baseline on the full validation split in bits per character, next to the best bigram counted from the training text (`bigram.py --counts-only`; 3.591 trained vs 3.581 counted, against 2.222 for the main model)
- [x] Grouped-query and multi-query attention (`train.py --n-kv-head`; on the main recipe over 3 seeds, 1 key/value head costs 0.003-0.018 bits per character for a quarter of the cache, and 2 cost 0.007 on average but swing from -0.017 to +0.022 between seeds, so the main model keeps 4)
  - [x] Run grouped checkpoints in the browser engine (`web/engine.js` caches only the shared key/value heads; `export_web.py` now takes grouped checkpoints)
  - [x] Add a third seed to check why 2 key/value heads did worse than 1 (it was the seeds: on seed 2 the 2-head model beat the baseline by 0.017, and over 3 seeds its seed-to-seed std is 0.024, about ten times the baseline's)
  - [x] Start grouped runs from the same weights and batches as the baseline (`train.py --paired-init`; over seeds 1337 and 1, 2 key/value heads land within 0.008 of the baseline on both, -0.002 on average through the cache, instead of +0.017 and +0.022)
  - [x] Repeat the paired check for multi-query attention (1 key/value head: +0.013 and -0.002 through the cache, so pairing didn't tighten the two-seed difference; over all five multi-query pairs it costs 0.008 bits per character, se 0.003)
- [ ] Exponential moving average of the weights
  - [x] `train.py --ema DECAY ...`, saved as `ema-DECAY.pt` without changing the run (on the main recipe, seed 1337: decay 0.99 is 0.006 bits per character better than the last step through the cache, 0.999 is 0.015 worse)
  - [x] Repeat on seeds 1 and 2, and decide whether the 0.99 average should become the main checkpoint (yes: better than the last step on all 3 seeds, by 0.006 bits per character on average through the cache, standard error 0.002)
  - [ ] Retrain `checkpoints/rope.pt` with `--ema 0.99`, commit the average as the main checkpoint and rebuild the demo from it
- [x] Seed-to-seed spread of the `small` config (`seeds.py`; std of 0.009-0.010 bits per character over 3 seeds, schedule gain 2.0% averaged over 4)
  - [x] Train several seeds at once (`seeds.py --jobs 2`, one thread each: a pair of seeds in 16.6 minutes instead of about 23 one after the other)
- [x] Keep the last step as well as the best-estimated one (`final.pt`, `seeds.py --pick both`; the last step was 0.011 bits per character better in all 4 runs where they differed)
- [x] Score both checkpoints on the whole validation split at the end of training (`val_full` in each checkpoint; about 3 s per checkpoint on one CPU core), and make the last step `seeds.py`'s default
- [x] Loss by context length (`evaluate.py --by-context`; the small model stops improving after about 16 characters of its 64)
  - [x] Counted in characters, to compare BPE with characters (`--by-context chars`; BPE also flattens after 33-64 characters, so the rest of its ~120-character window doesn't help)
  - [x] Train with a 32-character window and compare at equal context (`evaluate.py --window`; with a full window for every prediction, 2.260 against 2.276 bits per character over 2 seeds, inside the noise, and the 64-window model does better given only 32)
- [x] Loss by kind of character (`evaluate.py --by-class`; word starts are 18% of the characters but 34% of the main model's bits, and 72% of what rotary positions gained came from letters inside words)
  - [x] Cross it with context length (`--by-class --by-context`, checked with `--window N --stride 1`; word starts gain only 0.04 bits past 8 characters of context, and newlines are 54% of what the model gains from 16 to 64)
  - [x] Split newlines by where they fall and by line length (`--by-newline`; lines that go on carry 77% of the newline bits, and when a line's start comes into view at 64 characters its newline drops from 1.24 to 0.79 bits for lines of 41-56 characters but rises from 0.88 to 1.12 for lines of 33-40)
  - [x] Group line ends by syllables instead of characters (`--by-syllables`; at the same length, lines of 13+ syllables end with a newline 0.43 bits dearer, but in verse speeches alone that shrinks to 0.20 with a standard error of 0.14, so it is mostly prose lines, not counting to ten)
  - [x] Score line ends by their place in the speech, verse and prose apart (`--by-speech-line`; a prose speech's first newline costs 1.18 bits more than a line of the same length, the later ones 0.28-0.48 more, and the dear ones are the lines that start mid-sentence, whether or not a lowercase line start is in view)
  - [x] Swap the speaker's name to see whether the model knows who speaks in prose (`--swap-speaker`; it doesn't: under the names of the 3 most prose-heavy training speakers, a prose speech's first newline costs 0.001 bits more than under the 3 most verse-heavy, while single names move it by up to 0.15 bits)

## Acknowledgements

Built by following Andrej Karpathy's YouTube lecture [Let's build GPT: from scratch, in code, spelled out](https://youtu.be/kCc8FmEb1nY), which follows [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017). The dataset is [Tiny Shakespeare](https://github.com/karpathy/char-rnn).

## License

[MIT](LICENSE) © 2026 Abdul Raiyaan
