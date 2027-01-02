# Devlog

## 2027-01-02: Weight averages on two more seeds

**Why.** Yesterday decay 0.99 came out 0.006 bits per character better than the last step, but that was one training run. Before making the average the main checkpoint I wanted to know whether it holds on other seeds, so I ran the next roadmap step.

**What I did.** I trained the main recipe (rotary, warmup + cosine, weight decay 0.2) on seeds 1 and 2 with `--ema 0.99 0.995`, side by side with one thread each (31.6 and 31.0 minutes, slower than last time on this machine). I dropped 0.998 and 0.999 since they didn't help on seed 1337. Then I scored `final.pt` and both averages of each run through the key/value cache, one process per seed. The last steps score the same as the earlier seed 1 and 2 runs of this recipe (seed 1's loss through the cache is 1.5006 in both, seed 2's 2.160 bits per character), so the averages are compared against models I already know.

**The numbers.** Each average minus the last step of its own run:

| Decay | Scored | Seed 1337 | Seed 1 | Seed 2 | Mean (se) |
|---|---|---|---|---|---|
| 0.99 | default windows | -0.0054 | -0.0084 | -0.0039 | -0.0059 (0.0013) |
| 0.99 | through the cache | -0.0056 | -0.0087 | -0.0033 | -0.0059 (0.0015) |
| 0.995 | through the cache | -0.0048 | -0.0082 | -0.0030 | -0.0054 (0.0015) |

So 0.99 is better on every seed, both ways of scoring, about 4 standard errors from zero, and it edges out 0.995 on all three seeds by under a thousandth of a bit. Through the cache the averages land at 2.159, 2.156 and 2.157. The gain is small, about half of what weight decay 0.2 gave, but it costs nothing except a copy of the weights during training. My decision is yes: the 0.99 average should be the main checkpoint. Everything is in `results/ema_seeds_eval.txt`, and the README's EMA section has the three-seed table.

**Tests.** No code changed today. The full suite still passes (589 tests).

**Next.** Retrain `checkpoints/rope.pt` with `--ema 0.99`, commit `ema-0.99.pt` as the main checkpoint, and rebuild the browser demo from it.

## 2027-01-02: CLI argument validation in app.py

Earlier, running `python app.py` with a typo in the checkpoint path or an invalid port would start up and fail later with an unhandled exception or during server binding. Moving argument parsing into a dedicated `parse_args` function lets us catch these errors immediately before loading any weights.

The parser now verifies that the target checkpoint exists on disk as a file. It also introduces a `--port` flag (defaulting to 7860 or the `PORT` environment variable) and validates that the requested port falls within the standard range of 1 to 65535.

I added unit tests in `tests/test_app.py` covering default values, environment variable overrides, valid custom arguments, missing checkpoint paths, and out-of-range port numbers. All tests run without requiring Gradio installed.

## 2027-01-01: Moving averages of the weights (`train.py --ema`)

**Why.** Yesterday I noted that averaging the last part of a run might cut some of the noise that training adds on top of the seed. The standard way to do that is an exponential moving average of the weights, so I built it.

**What I did.** `train.py --ema 0.99 0.999` keeps one averaged copy of the model per decay. After every AdamW step, `update_ema` moves each copy towards the new weights. The update is the bias-corrected average, the same trick Adam uses: at step n the average keeps `beta = d(1 - d^(n-1)) / (1 - d^n)` of itself. So after one step it is exactly that step's weights, and it never holds any of the random starting weights. At the end each copy is saved as `ema-DECAY.pt`. Its loss is estimated on the very same batches as the last step, with the random state put back afterwards, and it is scored on the full validation split. `resume.pt` carries the averages, and resuming with different decays is refused. The average is plain arithmetic, so a run with `--ema` ends with the same `final.pt`, `ckpt.pt` and sample as one without.

**The numbers.** I trained the main recipe with decays 0.99, 0.995, 0.998 and 0.999 on seed 1337 (17.3 minutes). Compared with the last step of the same run, decay 0.99 scored 2.219 against 2.225 bits per character with default windows (-0.005), and 2.159 against 2.165 through the cache (-0.006). 0.995 was about the same (-0.005), 0.998 was no better (+0.001), and 0.999 was 0.015 worse. My reading is that with cosine decay the last step has mostly settled already, so a short average just smooths the last hundred or so noisy steps. A 1,000-step average reaches back to weights from when the learning rate was about twice as high and the model was clearly worse. This machine's CPU drifted from the committed `rope.pt` run after step 500 (2.225 against 2.222 for the last step), so I compared the averages only with this run's own `final.pt`. Everything is in `results/ema_eval.txt`.

**Tests.** New `tests/test_ema.py` (15 tests): the running update equals the bias-corrected weighted average computed directly; after one step the average is that step; a tied matrix is averaged once and stays tied; a run with `--ema` has the same checkpoints and sample as one without; the saved score is `evaluate.py`'s number; a resumed run ends with the same averages; and bad decays are refused before training.

**Next.** The gain is one trajectory's. Run seeds 1 and 2 with `--ema 0.99` before deciding whether the average should become the main checkpoint.

## 2027-01-01: Validate CLI arguments in sample.py

**Why.** `sample.py` accepted command-line arguments directly into generation without checking bounds. Passing a negative token count, negative temperature, zero sample count, invalid top-p, or a missing checkpoint path would either crash deep inside PyTorch execution or fail silently.

**What I did.** I added `validate_args` to `sample.py` and hooked it into `parse_args` so invalid inputs trigger standard argparse error messages with exit code 2. The validator checks that temperature and token count are non-negative, sample count and top-k are at least 1 when set, seed is non-negative when provided, top-p satisfies the probability range via `check_top_p`, and the checkpoint file exists. I also added unit tests covering valid parsing, each validation error condition, CLI error handling, and end-to-end sampling.

## 2026-12-31: Paired starting weights for multi-query attention

**Why.** Yesterday's paired runs left two open questions: does `--paired-init` actually make a seed-by-seed difference less noisy, and does it change the multi-query result? Multi-query (1 key/value head) only had ordinary-init numbers, where it shared nothing with the baseline but the seed number.

**What I did.** I trained the main recipe (rotary, warmup + cosine, weight decay 0.2) with `--n-kv-head 1 --paired-init` on seeds 1337 and 1, side by side with one thread each (18.7 and 18.8 minutes). With one key/value head, that head is the baseline's head 0, so the two models differ only in the key/value rows the multi-query model doesn't have. The paired baselines aren't committed, so I trained them again too. They came out exactly as yesterday: the same estimated loss at every evaluation and the same full-split scores, which is a nice check that a paired run is reproducible from its seed. Then I ran `seeds.py --baseline` with default windows and through the cache.

**The numbers.** Through the cache the multi-query model scored 2.179 on seed 1337 and 2.177 on seed 1, against the baseline's 2.166 and 2.179: +0.013 and -0.002 (mean +0.005, standard error 0.008). With default windows it was +0.010 and +0.000. With the ordinary init the same seed numbers had given +0.003 and +0.007, so this time pairing made the two differences further apart (0.015 against 0.004), not closer. Together with the 2-head result, where pairing pulled the two seeds together, my reading is that pairing removes the starting draw as a source of noise, but training itself still pulls two nearly identical models apart by about 0.01 bits per character. The estimated losses show this too: on seed 1337 the multi-query model was ahead at step 2000 on the very same batches and behind from step 2500. Over all five multi-query pairs I have (three ordinary, two paired), it is worse than the baseline on four, by 0.008 bits per character on average with a standard error of 0.003. So the earlier conclusion holds: a small, real cost for a quarter of the cache. Everything is in `results/paired_mqa_eval.txt`, and the README's paired table now has the multi-query rows.

**Next.** Two seeds per recipe isn't enough to measure a 0.005-0.01 effect here, paired or not. A cheaper way to cut the noise might be averaging the last few checkpoints of each run instead of training more seeds.

## 2026-12-31: Validate command-line options in seeds.py

I added early validation for command-line options in seeds.py so that invalid inputs fail immediately with clear error messages rather than causing confusing downstream errors during training or scoring.

Specifically, negative seed values are now caught before starting any training jobs, and non-positive evaluation stride values are rejected right away. Worker counts with --jobs were already required to be positive, and invalid choices for --pick are rejected by the argument parser.

I updated the tests in tests/test_seeds.py to verify that non-positive worker counts, negative seeds, non-positive strides, duplicate seeds, and invalid checkpoint picks are all rejected as expected.

## 2026-12-30: Paired starting weights for grouped-query runs

**Why.** Yesterday's write-up ended on a weak spot in the grouped-query comparison: a grouped model and the baseline on the same seed only shared the seed number. The smaller attention projection takes fewer numbers from the random generator, so every weight built after it and every training batch came out different, and each seed-by-seed difference carried the full seed-to-seed noise. I wanted runs that start from the same point apart from what the change itself removes.

**What I did.** New `paired_init_` in `model.py` re-draws every Linear and Embedding weight from its own `torch.Generator`, seeded by the run's seed and the weight's name (through SHA-256, since Python's `hash()` changes between processes). The fused `(C + 2 x nkv x H, C)` attention projection is drawn one head at a time, with a generator per name, part and head. Query head h is always head h; key/value head g is drawn as head g x group, the first query head it serves, so with 2 key/value heads the grouped model keeps the baseline's heads 0 and 2 and simply doesn't have 1 and 3. Biases and LayerNorm need no random numbers, and a tied output layer is drawn once, as the embedding. `train.py --paired-init` applies it right after building the model and then reseeds the global generator, so the batches, dropout masks and evaluation batches are the same whatever the model's shape. The flag goes into the checkpoint and the resume settings (older resume files count as without it). It's off by default, so every existing command trains exactly what it did before.

**The numbers.** I trained the main recipe (rotary, warmup + cosine, weight decay 0.2) with 4 and with 2 key/value heads under `--paired-init` on seeds 1337 and 1, two runs side by side with one thread each, and compared them with `seeds.py --baseline`. Through the cache the 2-head model scored 2.171 on both seeds against the baseline's 2.166 and 2.179, so the differences are +0.005 and -0.008 (mean -0.002, standard error 0.007); with default windows +0.006 and -0.004 (mean +0.001, se 0.005). With the ordinary init the same two seeds gave +0.017 and +0.022. So on these seeds most of that gap was the different starting draw, and from paired starts I can't see any cost to sharing keys and values between pairs of heads. What I can't claim from two seeds is that pairing makes the comparison less noisy in general: the paired baseline on seed 1 scored 2.179, 0.014 worse than the ordinary seed-1 baseline of the very same recipe, so the starting draw alone moves this model by that much. One thing that did clearly change: paired runs score the same evaluation batches, so their estimated losses during training follow each other (1.5476 against 1.5440 at step 4500 on seed 1337). Everything is in `results/paired_gqa_eval.txt`.

**Tests.** New `tests/test_paired_init.py`: the weights depend only on the seed, not on the global generator; the distribution is the ordinary one with every head a fresh draw; for 1 and 2 key/value heads, with learned and rotary positions, a grouped model has exactly the baseline's weights except the projection, whose query rows match and whose key/value head g is the baseline's head g x group; 4 key/value heads is the baseline; tied weights are drawn once; `train.py --paired-init` starts from exactly the paired weights; a grouped run and the baseline draw the same batches and generator states at every step with dropout on (and don't without the flag); and resuming refuses to mix the two inits. The whole suite passes (567 tests).

**Next.** More paired seeds would show whether pairing actually shrinks the seed-to-seed spread of a difference, and the same flag would make the multi-query comparison fairer too.

## 2026-12-30: Validate arguments and text inputs in prepare_malay

**Why.** When building a training corpus from Wikipedia, invalid parameters like negative or zero character targets or non-string inputs should fail immediately with an informative message rather than failing late during string manipulation or downloading pages.

**What I did.** I added type and value checks to `clean_paragraph`, `clean_article`, and `is_prose` so that non-string values raise a TypeError and non-positive length cutoffs raise a ValueError. In `build_corpus`, negative target character limits now raise a ValueError. In `main()`, I added validation for the parsed command-line flags to ensure that `--chars`, `--pages`, `--min-article-chars`, and `--min-paragraph-chars` must all be strictly positive.

**Tests.** I extended `tests/test_prepare_malay.py` with tests for non-string input rejection across the cleaning helpers, non-positive paragraph length thresholds, negative target sizes in `build_corpus`, and non-positive CLI flags in `main()`.

## 2026-12-29: A third seed for grouped-query attention

**Why.** Two days ago 2 key/value heads came out worse than 1 on both seeds, by 0.016-0.022 bits per character against the baseline, which made no sense to me: sharing keys between pairs of heads should cost less than sharing them between all four. I left myself a note that a third seed would show whether it held up, so today I ran it.

**What I did.** I trained the main recipe (rotary, warmup + cosine, weight decay 0.2) with `--n-kv-head 2` and `--n-kv-head 1` on seed 2, side by side with one thread each (23.6 and 25.0 minutes), and scored both `final.pt` files the three usual ways. The baseline's seed 2 was already trained for the weight decay sweep (2.219 / 2.160 / 2.160).

**The numbers.** On seed 2 the 2-head model scored 2.206 bits per character (2.143 through the cache), 0.017 better than the baseline and the best of all nine runs. The multi-query model scored 2.237 (2.177), 0.017 worse. Over three seeds through the cache:

| Key/value heads | Mean | Seed-to-seed std | Against the baseline, seed by seed |
|---|---|---|---|
| 4 (baseline) | 2.163 | 0.003 | |
| 2 | 2.170 | 0.024 | +0.017, +0.022, -0.017 (mean +0.007, se 0.012) |
| 1 | 2.172 | 0.006 | +0.003, +0.007, +0.017 (mean +0.009, se 0.004) |

So "2 is worse than 1" was the seeds. On average 2 and 1 key/value heads cost about the same, and the real finding is how noisy the 2-head runs are, about ten times the baseline's spread. Multi-query is worse on all three seeds, so that cost holds, now 0.003-0.018.

While writing it up I worked out why the seed-by-seed pairing is so much looser here than it was for weight decay. With weight decay both runs had the same shapes, so the same seed gave the same starting weights and the same batches. A grouped model's attention projection has fewer rows, so it takes fewer numbers from the random generator, and every weight after it and every batch come out different (the step-0 losses on seed 2 were 4.2148 and 4.2799). The pairs only share the seed number, so each difference carries the full seed-to-seed noise. Everything is in `results/gqa_eval.txt`, with both new training logs, and the README table now has all three seeds.

**Next.** The main model keeps 4 key/value heads. If I want to know whether 2 heads is really this noisy, I'd need more seeds, or runs that start from the same weights apart from the key/value rows.

## 2026-12-29: Validate split and load input arguments in data.py

Passing an empty sequence, an invalid split fraction, or an empty dataset file previously triggered downstream errors (such as zero-element tensors or division by zero during training). I added upfront argument validation in `data.py` to catch these issues immediately with clear errors.

In `split_text`, inputs are now checked to ensure the sequence is non-empty, `train_frac` is a valid numeric float strictly between 0 and 1, and the resulting split leaves both training and validation sets with at least one element. In `load_dataset`, empty paths, invalid path types, directory paths, and zero-byte files are now rejected with clear error messages. I also added `load_data` and `split_data` as direct aliases.

All existing data tests continue to pass, and new tests in `tests/test_data.py` verify validation on empty sequences, bad fraction types, empty partitions, invalid paths, directories, and zero-byte files.

## 2026-12-28: Grouped-query checkpoints in the browser engine

**Why.** Yesterday's grouped-query attention worked everywhere in Python, but `export_web.py` still refused a grouped checkpoint, because `web/engine.js` assumed every query head had its own keys and values. This was the last open sub-step of that roadmap item that doesn't need a GPU.

**What changed.** `web/engine.js` reads `n_kv_head` from the page's config (missing means one per query head). The fused projection now has `C + 2 x nkv x H` rows instead of `3C`, so for each token and layer the engine first slices out the keys and values of each of the `nkv` key/value heads, rotates the keys for RoPE, and pushes them into a cache that only has `nkv` heads. Then each query head `h` scores the keys of head `floor(h / (n_head / nkv))` and reads its values, the same mapping as `repeat_interleave` in `model.py`. The attention strip still averages over all 4 query heads. The engine checks that the head count divides `n_head` and that the projection has the right number of rows, so a config and weights that disagree fail with a message instead of writing nonsense. `export_web.py` no longer refuses grouped models: it keeps `n_kv_head` in the exported config only when it is smaller than `n_head`, so the blob of every existing page is exactly what it was. The spec table adds ", 1 shared key/value head" (Malay: ", 1 kepala kunci/nilai dikongsi") for grouped models only.

**Checking it.** I rebuilt `docs/index.html` and `docs/learned.html` from their checkpoints and spliced the new engine into `docs/bpe.html` and `docs/malay.html` (their checkpoints aren't in git). The first two came out identical to the old pages apart from the engine source, so the weights and the sample shown on load are unchanged, and all four pages write the same 600 tokens with the old and new engine from the same seed. I also retrained the multi-query model from yesterday (1 key/value head, seed 1337, main recipe; 2.226 bits per character on the full split, against 2.227 in `results/gqa_eval.txt`) and exported it to a page. On its float16 weights the engine's logits after a full 64-character window are within 3e-6 of PyTorch's, and over a 200-character writing session, past the first window so the cache slides, the probabilities stay within 2e-6 of PyTorch's sliding cache.

**Numbers (measured on a 2-core CPU, Node 22).** Writing 1,000 characters from `ROMEO:` at temperature 0.8, best of 3: 0.988 ms per character for the main page (4 key/value heads) and 0.851 ms for the multi-query page. The cache for a full window is 64 KiB instead of 256 KiB, and the page is 1.95 MB instead of 2.21 MB because the key and value rows of the projection shrink. The speed gap is small at this size, as it was in PyTorch, since most of the time per token is the matrix-vector products, not reading the cache.

**Tests.** New `tests/test_web_gqa.py`: the export ships `n_kv_head` and the smaller projection only for grouped models; the engine matches PyTorch's logits for 1, 2 and 4 key/value heads with learned and rotary positions; a multi-query writing session matches PyTorch's cache step by step through 40 tokens (sliding for rotary, re-priming for learned); a grouped BPE model works too; bad head counts and a projection that doesn't fit the config are refused; the page names the shared heads only when grouped, in both languages; and `export_web.py` writes a grouped page whose weights rebuild the checkpoint's model. The old test that expected the export to refuse grouped models now checks that ordinary exports leave `n_kv_head` out. With the old engine the new engine tests fail, and with the new one the whole suite passes (544 tests).

**Next.** The multi-query model is 0.003-0.007 bits per character worse than the main model, so the main page stays as it is. The open question from yesterday is still why 2 key/value heads did worse than 1; a third seed would show whether that holds up.

## 2026-12-28: Input and argument validation in bigram model

Added checks in `bigram.py` to catch invalid inputs early. `BigramLanguageModel` and `count_table` now reject non-positive vocabulary sizes, `score` checks that the log probability table is square, and `generate` requires non-negative generation lengths. The command line argument parser now verifies that dataset paths exist and are non-empty strings before starting training or scoring.

Created new unit tests covering all of these validation paths, ensuring that bad configurations fail immediately with clear error messages instead of raising obscure runtime exceptions deep inside tensor operations.

## 2026-12-27: Grouped-query attention

**Why.** Yesterday's note pointed at the first line's own words: whether a prose-like opening such as "Why, sir," or "Nay," makes the newline cheaper. I counted first. In the training text only 10.6% of the 6,175 speeches with a name are prose, and the opening word barely moves that: the most prose-leaning common opening, "If", is prose 30% of the time (69 speeches), "Nay" 18%, and "Why" sits right at the base rate (10% of 144). The validation split has only 104 prose first lines to test it on, so I parked that question and spent the day on something I'd been wanting to build anyway: sharing keys and values between attention heads, the trick newer models use to shrink the key/value cache.

**What changed.** `GPTConfig` has a new `n_kv_head` field and `train.py` a matching `--n-kv-head N`. The attention layer still has one `Linear`, but it now makes C query rows and N x H rows each of keys and values, so with 1 key/value head the projection is `(C + 2H, C)` instead of `(3C, C)`. Keys and values are viewed as `(B, nkv, T, H)`, go into the cache that way, get rotated for RoPE, and only then are repeated with `repeat_interleave` so query head h reads key/value head h // (nh / nkv). Caching before the repeat is what makes the cache smaller. `None` (the default) means one per query head, which builds exactly the same `(3C, C)` weight from the same random draws, so every old checkpoint loads strictly and every seed trains the same weights as before. `--n-kv-head 3` with 4 heads is refused before anything loads. `export_web.py` refuses grouped checkpoints, since `web/engine.js` gives every query head its own keys, and it drops `n_kv_head` from the page's config so `docs/index.html` and `docs/learned.html` rebuild byte for byte.

**The numbers.** I trained the main recipe (rotary, warmup + cosine, weight decay 0.2) with 2 and with 1 key/value head on seeds 1337 and 1, side by side with one thread each (16-18 minutes a pair), and compared with the baseline runs of the same seeds from the weight decay sweep:

| Key/value heads | Parameters | Seed 1337 | Seed 1 | Through the cache: seed 1337 | Seed 1 |
|---|---|---|---|---|---|
| 4 (baseline) | 808,513 | 2.222 | 2.226 | 2.163 | 2.165 |
| 2 | 742,977 | 2.238 | 2.245 | 2.180 | 2.187 |
| 1 | 710,209 | 2.227 | 2.233 | 2.166 | 2.172 |

Multi-query attention (1 head) is worse by 0.003-0.007 bits per character on every seed and score, about two of this recipe's seed-to-seed standard deviations, for 12% fewer parameters and a quarter of the cache (64 KiB for a full window instead of 256). I expected 2 key/value heads to land between 1 and 4, but it was the worst on both seeds, by 0.016-0.022. I don't have an explanation for that from two runs, so I'm just reporting it. Cached sampling got only a little faster, 0.954 to 0.862 ms per token with 1 head, because at this size the time per token is mostly overhead rather than reading the cache. The cache saving matters for big models with long windows, not for a 64-character one, so the main model stays as it is. Everything is in `results/gqa_eval.txt`.

**Tests.** New `tests/test_gqa.py` with 21 tests: no grouping (`None` or 4) gives identical weights and outputs; both committed checkpoints still load strictly; a grouped model gives the same logits as a plain model whose key and value rows were copied out to every query head by hand, for learned and rotary positions with 1 and 2 key/value heads; the projection and parameter count shrink by exactly 2 x (nh - nkv) x H x C per layer and the cache holds `(B, nkv, t, H)`; cached steps match a full forward pass; bad head counts are refused; the export refuses grouped models and leaves the page config as it was; old resume files match a plain run; and `train.py --n-kv-head 2` saves a model that loads back, while `--n-kv-head 3` exits with a clear message.

**Next.** If grouping is worth having in the demo, `web/engine.js` needs the same change: cache one key and value per group and let each query head in the group read it. I'd also like to know why 2 key/value heads did worse than 1, and a third seed would show whether that holds up.

## 2026-12-26: Does the model know who speaks in prose?

**Why.** Yesterday's table showed the first line of a prose speech is the expensive one: its newline costs 1.18 bits more than a line of the same length, and at that point the model has almost nothing to go on except the speaker's name. I left myself the question of whether it has picked up who tends to speak in prose. My first plan was to group first lines by speaker, but when I counted, the validation split is mostly *The Taming of the Shrew* and *The Tempest*, and most of its speakers (Prospero, Gonzalo, Miranda, Sebastian) never appear in the training text at all. Grouping by speaker would mostly be measuring names the model has never seen. So I turned it into an experiment instead: keep the text, change only the name.

**What changed.** New `evaluate.py --swap-speaker`. `speaker_prose_shares` counts each speaker's speeches and prose speeches by the same rule `prose_speeches` uses (I pulled the rule out into `_is_prose` so both share it). `pick_swap_speakers` takes the 3 training speakers with the highest share of prose and the 3 with the lowest, among those with at least 40 speeches and names of at most 8 characters. The length limit is there because prose lines run to about 54 characters and the name, its ":", the newline and the line all have to fit in the 64-character window. On Tiny Shakespeare that gives Clown (62% of 64 speeches in prose), POMPEY (53% of 58) and LUCIO (45% of 101) against WARWICK, YORK and HASTINGS (none of 98, 58 and 54). `first_lines` finds the name and first line of every speech, and `speaker_swap_bits` rebuilds the text with each name in place of the real one and predicts the line from the last 64 characters up to its newline. So each name gets the same amount of context, and the only thing that changes is the name. `speaker_swap_rows` compares the names line by line, verse and prose apart, for the newline and for the whole line.

**The numbers.** For the main model (`results/speaker_swap_eval.txt`), the real names give 0.962 bits on verse first-line newlines and 2.449 on prose ones. That prose number is exactly what `--by-speech-line` gave yesterday, which was a nice check that the two line up. Under the prose speakers' names, prose first lines cost 0.001 bits more than under the verse speakers' (standard error 0.009), and verse first lines cost 0.023 more (0.003). So there is no prose effect on prose lines and a very small one on verse lines. Single names matter much more than which group they're in: on verse lines Clown costs +0.149 and WARWICK +0.138, while LUCIO is -0.021. Every name except LUCIO makes the newline dearer than the real name does, so the model does use the name. It just doesn't use it to guess prose. The whole line moves by at most 0.013 bits per character for any name.

I checked that the answer doesn't depend on picking 3 names. With 5 a side (adding Shepherd and MERCUTIO against JULIET and CLARENCE), the main model's prose gap is -0.018 (0.005), the right way but tiny next to the 1.18 bits. The learned-position model goes the wrong way: prose speakers' names make its prose newlines 0.263 bits dearer (0.020), mostly because POMPEY and LUCIO cost it about 0.38 bits each. The standard errors are over lines, not names, and the name-to-name spread is far bigger, so my honest reading is that neither model has learned which characters speak in prose. It reacts to particular names, not to how those characters talk.

Scoring both checkpoints takes 13 seconds on the 2-core CPU, because only the 913 first lines that fit are scored, under 7 names each (the real one and the six swaps).

**Tests.** New `tests/test_speaker_swap.py` with 10 tests: prose shares on a hand-built text; the picker takes the extremes, respects its limits on speeches and name length, breaks ties, and refuses bad arguments; the real choice on Tiny Shakespeare is the six names above; `first_lines` finds each name and line, including a name at the very start; every swapped score matches a forward pass over the rebuilt text by hand, and swapping in the real name gives identical bits; lines a long name won't fit beside are left out; bad names, a name with characters the model doesn't know, a window too big and BPE are refused, and the model's mode is left alone; a planted speaker effect comes out exactly; the command line prints the table and refuses `--kv-cache` and BPE; and the README's numbers are what both checkpoints give.

**Next.** The name doesn't help the model guess prose, so the first prose line stays expensive. The only other thing in view is the line itself. Checking whether the first line's own words (a prose-like opening such as "Why, sir," or "Nay,") make its newline cheaper would show whether the model reads prose from the words when it can't from the speaker.

## 2026-12-26: Validate KVCache arguments and update tensors

**Why.** If `KVCache` was constructed with an invalid layer count or passed mismatched key and value tensors during an update, execution failed later with cryptic indexing errors or shape mismatches inside `torch.cat`. Checking inputs up front gives clear error messages.

**What changed.** `KVCache.__init__` now validates that `n_layer` is a positive integer. `positions` and `update` check that `layer` is a valid layer index in `[0, n_layer)`. In `update`, key and value inputs are checked to be 4D tensors with matching shape, dtype, and device. Subsequent updates check that batch size, head count, head dimension, dtype, and device match the tensors already cached for that layer.

**Tests.** Added unit tests in `tests/test_kv_cache.py` covering invalid `n_layer` values and types, layer bounds, non-tensor inputs, wrong tensor dimensionality, key and value shape and dtype mismatches, and conflicts with previously cached tensors.

## 2026-12-25: How soon the model treats a speech as prose

**Why.** The syllable tables ended on prose: most of what looked like syllable counting was the model telling prose from verse, because a prose line can stop anywhere. I left myself the question of how early in a speech it can tell. If it starts every speech assuming verse, the cost should be worst on the first line and drop once it has seen something prose-like.

**What changed.** New `evaluate.py --by-speech-line`. `speech_line_positions` numbers every line-ending newline by its line's place in the speech (1 for the first line after the speaker's name), restarting at each name and giving no place to the lines of a speech whose name isn't in the text, since the validation split starts mid-speech. It also records the latest line start in the speech so far that begins in lowercase, which is the same clue `prose_speeches` uses to call a speech prose. `speech_line_rows` keeps the line ends whose line start was in view, gives each one a residual against all kept line ends (verse and prose together) on lines of the same length and kind of end, and reports rows by place in the speech for verse and prose apart, with prose also split by whether that lowercase line start was inside the context. I moved the residual code out of `line_feature_rows` into `_group_residuals` so both use the same thing; the syllable tests, README numbers included, still pass.

**The numbers.** With `--window 64 --stride 1` (`results/speech_line_eval.txt`), the main model's newline on the first line of a prose speech costs 2.449 bits, 1.182 more than lines of the same length that end the same way (standard error 0.184, 104 line ends). On the second line the extra is 0.475 (0.126), and from the third line on it stays between 0.28 and 0.42. Verse lines sit just below zero at every place (-0.110 over all of them). So the model does change its bet after the first line, but prose lines never get as cheap as verse.

The clue split didn't show what I expected. I thought seeing a lowercase line start would be what makes prose newlines cheaper. It's the other way round: on the second line and later, the prose line ends with a lowercase start in view cost 0.42-0.67 bits extra, and the ones without cost about what verse does (-0.36 to +0.08, but from only 10-60 line ends a row). Looking at what lands on each side explained it. Because only line ends with their own line start in view are kept, a line that starts in lowercase always has its clue in view, so the "no clue" side is just prose lines that start with a capital, which look and end like verse. The split is sorting lines by whether they start mid-sentence, not by what the model knows. A line that starts mid-sentence can stop anywhere, so knowing it's prose doesn't help much. The learned-position model shows the same shape, a bit bigger: +1.402 on the first line, +0.39 to +0.70 later.

Scoring both checkpoints this way took 6 minutes 23 seconds on the 2-core CPU.

**Tests.** New `tests/test_speech_lines.py` with 11 tests: places in the speech on a hand-built excerpt (including a speech with no name before it, and a name restarting the count after a blank line), with the latest lowercase line start; residuals are exactly zero when bits only depend on line length and kind of end; a planted +2 bits on first prose lines shows up as exactly +1 against the verse copies of the same line; rows cover every shared line end with a known place and the clue split adds back up; "clue in view" matches a brute-force search of the context text for random context lengths; bad arguments are refused; the shared residual code still makes `line_feature_rows` residuals sum to zero; `loss_by_speech_line` matches `per_target_nll` and leaves the model's mode alone; BPE and `--kv-cache` are refused with clear errors; the command line prints both tables; and the README's numbers are what both checkpoints give, rebuilt from one forward pass per line end so it runs in seconds.

**Next.** The first prose line is the expensive one, and the model has nothing to go on there except the speaker and the line itself. Checking whether some speakers (clowns, servants) get cheaper first prose lines than others would show whether it has picked up who tends to speak in prose.

## 2026-12-25: Input tensor validation in GPT forward pass

While GPT.generate already validated its input tensor for type, rank, dtype, and context length, GPT.forward lacked early input validation. Passing an invalid tensor type, incorrect tensor rank, or mismatched targets would either fail with an obscure error deep in embedding or attention layers, or run compute across the entire model before failing at the final cross-entropy loss computation.

I added upfront validation for idx and targets at the start of GPT.forward. Both idx and targets must be 2D integer tensors. idx must have non-zero sequence length and cannot exceed block_size (accounting for cached positions when using a KV cache). When targets are provided, their shape must match idx. Target tensors are also explicitly cast to long for cross-entropy to cleanly support int32 label tensors.

Unit tests now verify each invalid case for idx and targets, including non-tensor inputs, wrong ranks, empty sequences, block_size overflow with and without cache, dtype mismatches, and shape mismatches.

## 2026-12-24: Is the model counting syllables or characters?

**Why.** Yesterday's `--by-newline` table showed the model keeps track of how long a line is, and I left the question of whether it is just counting characters or something closer to syllables. Iambic pentameter is ten syllables, not a fixed number of letters, so if the model had picked that up, a newline should be cheaper on a ten-syllable line than on another line of the same length in characters.

**What changed.** New `evaluate.py --by-syllables`. `word_syllables` counts syllables from spelling alone: runs of vowels, minus a silent final "e" (but not in "little" or "thee"), minus silent "-ed" and "-es" (but not in "wanted", "rises" or "troubled"), plus a few vowel pairs that are two syllables ("being", "quiet", "cruel", "Gremio"), and an apostrophe drops a vowel the way the verse does ("lov'd" is one). I tuned it on a hand-counted word list and 30 random lines, then checked it on 40 fresh random line ends that I counted by hand: 34 exactly right, five off by one and one off by two. One of those misses was "special", which I then fixed, so it is 35 now. The rest are compounds ("elsewhere", "something", "farewell"), "lieu" and "Signior". `line_feature_rows` takes the line-ending newlines whose line start was in view and gives each one a residual: its bits minus the average for lines of exactly the same length that end the same way (speech goes on, or speech ends). It can also hold the number of words fixed, and keep only verse or prose speeches. `prose_speeches` calls a speech prose if any of its lines starts in lowercase, since verse always starts a line with a capital and prose is broken wherever the page ran out.

**The numbers.** With every prediction seeing exactly 64 characters (`--window 64 --stride 1`; `results/syllable_eval.txt`), ten syllables is by far the commonest count (966 of 2,597 line ends). Against lines of the same length and kind of end, the main model's newline is 0.116 bits cheaper on ten-syllable lines (standard error 0.044) and 0.430 dearer on lines of 13 or more (0.103). Holding words fixed too barely changes that (-0.100 and +0.372), and grouping by words with syllables held fixed leaves every row within 0.12 bits of zero. Shuffling syllable counts among lines with the same length, ending and word count, the 0.31-bit gap between 12+ and 10-11 syllables came up in 1 of 5,000 shuffles.

So for a while it looked like the model was counting syllables. Then I split verse from prose. Prose speeches are 16% of the line ends but 61% of the 13+ syllable ones, and their newlines cost 1.3-2.3 bits at any length, because a prose line can stop anywhere. Inside verse speeches alone, ten syllables is -0.052 (0.044) and 13+ is +0.200 (0.137), and the 12+ gap came up in 251 of 5,000 shuffles. The learned-position model is the same: +0.466 for 13+ over all lines, +0.122 in verse, with its verse gap reached by 1,603 of 5,000 shuffles. So the honest answer is no, I can't see it counting to ten. Most of the syllable effect is the model telling prose from verse, and a line that packs a lot of syllables into its characters is a clue that it's prose. A small ten-syllable effect in verse is still possible, but 872 lines aren't enough to show it.

One thing I got wrong first: I only compared lines of the same length, not the same kind of end. Eight-syllable verse lines came out 0.6 bits cheap, and when I looked at them most were short one-line replies ending in a full stop, which are cheap because the speech ends there. Grouping by kind of end as well fixed that (-0.308 with a standard error of 0.147 now), so it is the default.

Scoring both checkpoints this way took 533 seconds on the 2-core CPU.

**Tests.** New `tests/test_syllables.py` with 15 tests: `word_syllables` matches about 100 hand-counted words, with its known misses pinned so a change to them shows up; whole lines count right (pentameter lines are 10, "To be, or not to be" 11); residuals are exactly zero when the bits only depend on length and kind of end, and when they depend on length and words with words held fixed; a planted ten-syllable effect shows up; the rows cover every line end that has a partner and their residuals add to zero; `prose_speeches` marks a speech with a lowercase line and nothing else; verse and prose filters keep the right line ends; out-of-view line starts are left out; bad arguments, BPE and `--kv-cache` are refused with clear errors; the command line prints the tables; and the README's numbers are what `checkpoints/rope.pt` gives. That last one rebuilds the stride-1 score for just the line ends, one forward pass each, so it takes seconds instead of minutes.

**Next.** If the model is mostly telling prose from verse, the cleaner next question is how early in a speech it can tell. Scoring line ends by their position in the speech (first line, second line, ...) for prose and verse separately would show whether the gap opens once it has seen a lowercase line start.

## 2026-12-23: Where the newlines fall, and how the model decides a line is done

**Why.** Yesterday's crossed table said newlines are 54% of what the model gains from 16 to 64 characters of context, and I guessed that was because it has to see where a line began to know when a line of verse is long enough. That was only a guess. I wanted to check it by splitting the newlines by where they fall and asking whether a line's newline gets cheaper exactly when its start comes into view.

**What changed.** New `evaluate.py --by-newline`. `newline_kinds` labels every newline as one of four kinds: after a speaker's name, the end of a line when the speech goes on, the end of a speech, or a blank line. A line ending in ":" only counts as a name if a blank line comes before it, because 161 lines of verse in the validation split also end in a colon. It also records where each line began. `newline_rows` gives each kind's bits per character, split by whether the prediction's context reached back to the newline before its line, and `line_end_rows` groups the line-ending newlines by line length in 8-character buckets. Both read the per-target nats from `per_target_nll`, so they use the same windows as the main score and work with `--stride` and `--window`. Character checkpoints only, like `--by-class`.

**The numbers.** On the default score, the main model's "all newlines" row is 0.925 bits, the same as the newline row of `--by-class`. The newline after a name costs 0.015 bits, the end of a speech 0.419 (97.5% of last lines end in `.`, `?` or `!`, against 15.2% of the other lines), and the lines that go on 1.906. Those lines are 37% of the newlines and 77% of the newline bits. The real test was scoring the same newlines with `--window N --stride 1` at 16, 32 and 64 characters (`results/newline_eval.txt`):

| Line length | Line ends | 16 chars | 32 chars | 64 chars |
|---|---|---|---|---|
| 1-24 | 380 | 1.283 | 1.822 | 1.777 |
| 33-40 | 685 | 1.516 | 0.880 | 1.115 |
| 41-56 | 1,323 | 1.986 | 1.239 | 0.792 |
| All | 2,597 | 1.658 | 1.235 | 1.074 |

So the guess was half right. The model does keep track of how long the line is. Lines of up to 24 characters can be seen whole at 32 and at 64, and they barely change between the two (by 0.05 bits at most per bucket). Lines of 41-56 characters only come into view at 64, and their newlines drop from 1.239 to 0.792 bits. But seeing the start doesn't just help. Lines of 33-40 characters also come into view at 64 and get dearer, and lines of 17-32 go from 0.69 to 1.48 bits when the window goes from 16 to 32 and their start comes into view. I think the model has learned how long a line usually is (41-48 characters is the commonest length), so once it can tell a line is still short, it bets against ending it. Seeing more of a line without its start also helps: lines of 33-56 are out of view at both 16 and 32, but their newlines get 0.6-0.9 bits cheaper at 32, because 32 characters with no newline already says the line is at least that long. Most lines are long ones, so overall it pays off.

The 32- and 64-character runs took 102 and 239 seconds on the 2-core CPU. The 16-character one took 645 seconds, but only because the test suite was running at the same time.

**Tests.** New `tests/test_newlines.py` with 13 tests: the four kinds on a small excerpt (including a line of verse ending in a colon, a name at the very start and after a leading blank line, and a newline at the very end), with every line's start; the kinds and both sides of the split add back up, and "all newlines" matches `class_rows`; "in view" agrees with looking for the newline in the context text itself, for random contexts; line ends land in the bucket for their line length; `loss_by_newline` matches `loss_by_char_class` with and without `--stride`, leaves the model's mode alone and refuses BPE; with an 8-character window and stride 1, short lines are always in view and long ones never; the command line prints the tables and refuses BPE and `--kv-cache` with a clear error; and the README's numbers are what `checkpoints/rope.pt` gives.

**Next.** Whether the model is just counting characters or counting syllables or stresses (iambic pentameter is ten syllables, not a fixed number of letters) is the obvious follow-up. Grouping line ends by syllable count instead of character count would tell them apart.

## 2026-12-23: Validate inputs to StreamDecoder and BPETokenizer.train

Previously, invalid inputs to BPETokenizer.train or StreamDecoder failed with obscure internal errors. Passing a non-string or non-integer vocab size to BPETokenizer.train raised deep errors inside regex findall or the range loop, while StreamDecoder accepted non-callable arguments, non-integer token IDs, and out-of-range IDs. For BPE decoders in particular, passing a negative ID would silently wrap around in Python's vocabulary list rather than alerting the caller.

I added upfront type and bounds validation to BPETokenizer.train and StreamDecoder. BPETokenizer.train now verifies that text is a str, vocab_size is an integer of at least 256, and verbose is a bool. StreamDecoder verifies that to_bytes is callable and can take an optional vocab_size. In push(i), it checks that i is an integer (specifically excluding bool) and within [0, vocab_size) if specified, or non-negative otherwise, and confirms that to_bytes returns bytes. I also added StreamingDecoder as an alias to StreamDecoder, and passed vocab_size from both CharTokenizer.decoder() and BPETokenizer.decoder().

Unit tests in tests/test_tokenizer.py now cover all the new rejection cases: non-string text, invalid or sub-256 vocabulary sizes, non-callable to_bytes, invalid ID types, and out-of-range token IDs on both raw decoders and tokenizer instances.

## 2026-12-22: Which kinds of character use the long context

**Why.** Yesterday's `--by-class` table showed word starts are where the bits go, and I left myself the question of whether they would get better with more context. `--by-context` and `--by-class` each answered half of that, but on their own neither could say which kind of character the far end of the 64-character window actually helps.

**What changed.** `evaluate.py --by-class --by-context` now crosses the two. New `class_context_rows` takes the per-target nats and context lengths from `per_target_nll` and puts every target in a cell for its kind of character and its power-of-two bucket of context, with the cell's count and standard error; `loss_by_class_and_context` runs it on a checkpoint. The command prints one table per checkpoint with a row per kind of character plus an "all" row, then a table of cell counts with the largest standard error in each row, because the short-context cells are small (61-98 examples for capitals, newlines and punctuation at 1-2 characters of context). Each kind's cells average back to its `--by-class` row and the "all" row is exactly the `--by-context` table. Like `--by-class`, it only takes character checkpoints.

**The numbers.** Because the one-pass table is noisy at short context, I also scored the main model once per window with `--window N --stride 1`, so every prediction sees exactly N characters (`results/class_context_eval.txt`). Bits per character on the full validation split:

| Context (chars) | 1 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| Word start, lowercase | 4.346 | 4.021 | 3.990 | 3.977 | 3.978 |
| Inside a word, lowercase | 3.643 | 1.816 | 1.801 | 1.799 | 1.801 |
| Space | 1.789 | 0.685 | 0.640 | 0.597 | 0.581 |
| Newline | 1.742 | 1.167 | 1.090 | 0.838 | 0.730 |
| All | 3.626 | 2.218 | 2.188 | 2.167 | 2.161 |

So the answer to yesterday's question is no, not with this model: word starts gain only 0.04 bits after the first 8 characters, and spelling is done by then too. What the rest of the window buys is mostly knowing when to stop. Newlines go from 1.09 bits at 16 characters to 0.73 at 64, I think because the model needs to see the start of the line to know when a line of verse is long enough. Of the 0.027 bits per character gained between 16 and 64 characters, 54% comes from newlines, which are only 4% of the characters, 33% from spaces and 8% from word starts. The one-pass crossed table shows the same pattern on the learned-position checkpoint too (newlines 1.155 at 9-16 characters, 0.795 at 33-64). The 16-character stride-1 run took 50 seconds on the 2-core CPU; longer windows take longer.

**Tests.** Five new tests in `tests/test_evaluate.py`: cells add back up to `class_rows` and to the plain context buckets, with the right counts and standard errors, and mismatched lengths are refused; a target charged a known number of bits for its class and bucket lands in exactly that cell; on a small model the cells match `loss_by_char_class` and `loss_by_context`, with and without `--stride`, refuse BPE and leave the model's mode alone; the command line prints the crossed tables only when both flags are given, for `--by-context` and `--by-context chars`; and the README's numbers are what the committed checkpoints give.

**Next.** Whether a bigger model picks word starts better is still open, but it needs a longer training run than fits on this CPU. A cheaper next step would be splitting newlines by where they fall (after a speaker name, inside a speech, before a blank line) to check the line-length explanation.

## 2026-12-22: Validating model configurations early

Model configurations previously allowed invalid settings like negative dimensions, zero sequence lengths, non-divisible embedding and head counts, or out-of-range dropout rates to pass silently through initialization, only to fail later during tensor operations or layer construction with obscure errors.

Added a post-init check on GPTConfig that catches invalid parameter values immediately with clear error messages. New test functions cover every field constraint on the configuration dataclass.

## 2026-12-21: Where the bits go, by kind of character

**Why.** Every number so far has been one average over the whole validation split, or that average split by how much context each prediction had. Neither says *what* the model finds hard. I wanted to know which characters the 2.222 bits per character are actually spent on, and which kinds of character the extra context over a bigram (and the switch to rotary positions) helped with.

**What changed.** New `evaluate.py --by-class`. `char_classes` labels every character of the text as a word start or a letter inside a word (each split into lowercase and capital), a space, a newline or punctuation. A letter is inside a word if the character before it is a letter, or an apostrophe that follows a letter, so "I'll" is one word but "'tis" starts at the "t". `class_rows` takes the per-character nats from `per_target_nll` (the same windows as the main score, so `--stride` and `--window` work) and adds each one to its target's class, reporting the class's share of the characters, its share of the bits and its own bits per character. `bigram_by_char_class` does the same with the bigram table counted from the training text (`bigram.count_table`, add-one smoothing), and the command prints that next to the checkpoints as the one-character-of-context reference. It only takes character checkpoints: a BPE token often holds the end of one word, a space and the start of the next, so its bits can't be shared out honestly. A BPE checkpoint or `--kv-cache` with it gives a clear error instead of a traceback.

**The numbers.** Full validation split, back-to-back windows, bits per character (`results/class_eval.txt`; the whole run takes about 8 seconds on the CPU):

| Character | Share | Bigram (counted) | Learned | Main (rotary) | Main's share of bits |
|---|---|---|---|---|---|
| Word start, lowercase | 14.3% | 4.317 | 4.043 | 4.000 | 25.7% |
| Word start, capital | 3.9% | 5.229 | 4.742 | 4.681 | 8.2% |
| Inside a word, lowercase | 52.1% | 3.521 | 2.009 | 1.864 | 43.7% |
| Inside a word, capital | 5.3% | 4.681 | 2.902 | 2.850 | 6.8% |
| Space | 14.9% | 1.927 | 0.738 | 0.643 | 4.3% |
| Newline | 4.0% | 1.797 | 0.954 | 0.925 | 1.7% |
| Punctuation | 5.5% | 5.775 | 3.911 | 3.873 | 9.6% |

The clearest finding is that picking the next word is where the model struggles. Word starts are 18.2% of the characters but 33.9% of the main model's bits, at about 4 bits each, and the GPT only beats the bigram there by 6-11%. Lowercase letters inside a word drop by 43-47% and spaces by 62-67%, so once a word has started the model mostly knows how to spell it and when to end it. Capitals inside a word are 99% speaker names on their own lines (`ROMEO:`), which it can finish after a letter or two. I also split the 0.104 bits per character that the main model gained over the learned-position model: 0.076 of it (72%) comes from lowercase letters inside words and 0.014 (14%) from spaces, and only 0.009 from word starts. So rotary positions made it a better speller but not a better chooser of words. Both GPTs beat the bigram on every class, and the main model beats the learned one on every class too.

**Tests.** Eight new tests in `tests/test_evaluate.py`: `char_classes` labels a line with a speaker name, an apostrophe inside a word, one at a word start and a hyphenated word correctly; class rows add back up to the total characters, the total bits and 100% of both shares; a target that costs a known number of bits per class lands in its own row exactly; `loss_by_char_class` averages back to `evaluate_text` (also with `--stride 3`) and leaves the model in training mode if it was; BPE is refused; the bigram rows average to `bigram.py`'s own score; the command line prints the side-by-side table with the same numbers as the functions, and refuses BPE and `--kv-cache` with exit code 2; and the README's numbers are what the committed checkpoints give.

**README.** New "Where the bits go" section under the results, a line in the options list, a paragraph on `--by-class`, a row in the "How it works" table, the tests paragraph, the project structure line for `evaluate.py`, and a ticked roadmap item.

**Next.** Word starts are the obvious target. It would be interesting to see whether they get better with more context than with a bigger model, using `--by-class` together with `--by-context` on the 32- and 64-character window checkpoints.

## 2026-12-21: Input validation and error handling for tokenizers

Both `CharTokenizer` and `BPETokenizer` assumed callers would only ever pass strings to `encode` and lists of valid integers to `decode`. Passing a non-string to `encode` could raise obscure internal errors like regex match errors or key errors, while `decode` would fail with an unhandled `KeyError` or `IndexError` when given an out-of-range token id. Even worse, `BPETokenizer.decode` quietly treated negative token ids as reverse indices into its vocabulary list instead of catching them.

I added type and value checks to both tokenizers. Calling `encode` with anything other than a string now raises a clear `TypeError`. In `decode`, inputs must be a list or tuple of integers; non-integer elements (including booleans) raise `TypeError`, and negative or out-of-range token ids raise a `ValueError` indicating the valid range `[0, vocab_size)`.

New unit tests in `tests/test_tokenizer.py` verify that `encode` and `decode` on both tokenizer implementations reject invalid input types, unknown characters, and out-of-range ids while continuing to accept lists and tuples of valid ids.

## 2026-12-20: The bigram baseline in bits per character, and the best bigram by counting

**Why.** Every GPT number in the README is bits per character on the full validation split, but the bigram baseline at the top of the results table was still a loss estimated from 200 random batches of 8 characters. It was the one row not on the same scale as the rest. I also wanted to know how good that baseline really is: a bigram is only a 65 x 65 table, so the best one can be written down by counting, and I'd never checked whether the trained one gets there.

**What changed.** `bigram.py` used to load the text, split it and seed the generator at import time, so nothing in it could be tested without doing all that. Now the module only defines things and `main()` does the work. It uses `split_text` like `train.py` and `evaluate.py` (for characters that gives exactly the same tensors as the old token split), and the seed and order of random calls are unchanged, so the training log and the sample are identical to before, line for line. Two new functions: `count_table` counts how often each character follows each other one in the training text, adds `alpha` to every cell (add-alpha smoothing) and normalises each row into log-probabilities; `score` scores any bigram table on every character after the first, the same rule `evaluate.py` uses, so the numbers line up with the GPT checkpoints. After training, `bigram.py` prints a table with the trained model and the counted table side by side. `--counts-only` skips training and takes about a second, and `--alpha` sets the smoothing.

**The numbers.** Full validation split, 111,540 characters (`results/bigram_eval.txt`):

| Bigram | Train loss | Val loss | Bits/char |
|---|---|---|---|
| Trained, 3,000 steps | 2.4612 | 2.4889 | 3.591 |
| Counted, alpha 1 | 2.4546 | 2.4819 | 3.581 |
| Counted, alpha 0.1 | 2.4522 | 2.4838 | 3.583 |
| Counted, alpha 0 | 2.4519 | inf | inf |
| Uniform over 65 characters | | 4.1744 | 6.022 |

The trained bigram is 0.010 bits per character behind the counted one, so the lecture's 3,000 steps get almost all the way. The plain counts (alpha 0) are the lowest possible loss on the training text, 2.4519, and the trained model is 0.009 nats above that. On validation they score infinity: 23 character pairs (187 validation characters in all), such as `Aj` and `rz`, never appear in the training 90%, so plain counts give them probability 0. Any amount of smoothing fixes that, and more smoothing helped a little here (alpha 1 beats 0.1 and 0.01). I picked alpha 1 as the default without tuning it on validation, since it's the textbook add-one choice. Against the main model's 2.222, the GPT is 1.36 bits per character better than the best bigram, and since a bigram table is the best you can do with one character of context, that whole gap comes from reading further back.

**Tests.** New `tests/test_bigram.py` (11 tests): importing `bigram` no longer loads or trains anything; `count_table` is exactly the normalised pair counts, smoothing gives every cell a share and an unseen row a uniform one, and bad input is refused; `score` matches a plain loop and skips the first token; a uniform table scores log2(65); the plain counted table beats 20 random tables and a smoothed one on the text it was counted from; a bigram model trained on a toy sequence converges to that counted table's loss; `--alpha` below 0 is refused; `--counts-only` prints no training or sample; and the full-split numbers in the README (3.581, 6.022, and the infinite loss at alpha 0) are what the script prints.

**README.** The results table has a bits-per-character column now (6.022, 3.591, 2.327, 2.222), with a few sentences under it on the counted baseline. I also added `--counts-only` to the quick start, a row for `count_table` and `score` in the "How it works" table, the new tests to the tests paragraph, and a ticked roadmap item.

## 2026-12-19: Weight decay 0.2 goes into the main model and the demo

**Why.** Yesterday's third seed settled that `--weight-decay 0.2` on the weight matrices only beats the main recipe on every seed and every score (0.013 bits per character on average, 5-8 standard errors from zero). The open roadmap item was to actually ship it: retrain `checkpoints/rope.pt` with it and rebuild the browser demo, so the better model is the one people use.

**What changed.** I retrained seed 1337 on both cores: `python train.py --config small --pos-emb rope --lr-schedule cosine --weight-decay 0.2 --max-iters 5000 --eval-interval 500`. It took 11.9 minutes and kept step 5,000 (val loss estimate 1.5390). That checkpoint is now `checkpoints/rope.pt`, so `sample.py`, `app.py` and `docs/index.html` pick it up with no code changes. I rebuilt `docs/index.html` with `python export_web.py`. Apart from the weights and the sample shown on load (meant to change, since the weights are new), only two lines of the page changed: the training row ("12 min" instead of "11 min") and the validation loss (1.54 instead of 1.55). I retook `assets/demo.png` from the rebuilt page in headless Chromium the same way as last time (1440 x 900 at 1.5x, seeded `Math.random`, 600 characters at normal speed), with no page errors.

**The numbers.** Full validation split, bits per character (`results/train_log_rope_wd02_main.txt`):

| | Learned (`ckpt.pt`) | Rotary, cosine (old main) | Rotary, cosine, weight decay 0.2 (new main) |
|---|---|---|---|
| Back-to-back windows (default) | 2.327 | 2.237 | 2.222 |
| Through the cache (`--kv-cache`) | 2.272 | 2.178 | 2.162 |

Scored the way the page writes, the new main model is 0.016 bits per character better than the one it replaces and 0.110 better than the learned model. The two-core run landed exactly on the one-thread sweep run (2.222, loss 1.5405), so the thread count didn't matter. Its weights match the sweep's too: the matrices have an L2 norm of 35.5 against 46.2 before, and the LayerNorm gains average 1.065 against 1.003. The train/val gap at the last step is 0.203 nats, against 0.206 before, so the stronger decay didn't change how much it overfits by much; it mostly helped both losses.

**The rest.** The README's results table, the sentence under it, the weight decay section, the sample (same command, cut at the last whole speech), the quick start training command, the main page paragraph, the hyperparameter table, the project structure and the roadmap now describe the new model. Two lines in the weight decay section compared against "`checkpoints/rope.pt`" meaning the old model, so I changed them to "the main checkpoint of the time" to keep them true.

**Tests.** `tests/test_main_checkpoint.py` now checks the main checkpoint was trained with `weight_decay` 0.2 and `decay_all` off, and a new test checks what that does to the saved weights: the matrices' L2 norm is under 40 and the mean LayerNorm gain is over 1.03. I also raised the required margin over the learned model from 0.07 to 0.09 bits per character. Putting the old checkpoint back in place makes exactly those three tests fail (no `weight_decay`, norm 46.2 and gain 1.003, and a margin just under 0.09), so they really pin the new model. The byte-for-byte rebuild of `docs/index.html`, the page's weights matching PyTorch's logits and sliding-cache probabilities, and the saved full-split score matching `evaluate.py` are already covered by existing tests against the new file. 347 tests pass.

**Next.** Every CPU-sized improvement that has shown a real gain is now in the main model. The remaining roadmap item is the `full` config on a Colab T4, which needs a GPU.

## 2026-12-19: Validate data loader arguments and add unit tests for data module

**Why.** `data.py` handles reading the corpus, splitting into training and validation strings, and sampling random chunk batches for training. It lacked dedicated unit tests in `tests/`, and `get_batch` did not check that the input tensor was 1D or that batch size and block size were valid. If `block_size` equaled or exceeded data length, PyTorch threw an internal `randint` error rather than a clear diagnostic message.

**What changed.** Added argument validation in `data.py`: `get_batch` now validates that `data` is a 1D tensor, `batch_size` and `block_size` are strictly positive, and `len(data) > block_size`. `split_text` also checks that `train_frac` is strictly between 0 and 1. Added a test suite in `tests/test_data.py` covering `split_text`, `get_batch`, `pick_device`, and `load_dataset`.

**Tests.** Seven new tests verify correct output shapes `(B, T)` and target offset alignment, device placement, validation error messages on invalid arguments, dataset loading from disk, and handling of missing paths. All tests pass.

## 2026-12-18: A third seed for weight decay 0.2, and comparing recipes seed by seed

**Why.** The open question on the roadmap was whether `--weight-decay 0.2` (matrices only) earns a new main checkpoint. Over two seeds it was 0.012 bits per character better than the default, which is about one seed-to-seed standard deviation of the learned model, so not enough on its own to retrain `checkpoints/rope.pt` and rebuild the demo. I wanted a third seed, and a proper way to read it: the two recipes share the seed, so the natural number is the difference within each seed, not two means side by side.

**What changed.** New `seeds.py --baseline CKPT ...`. It scores a second recipe's checkpoints exactly like the runs (same step choice, `--stride` or `--kv-cache`), pairs each run with the baseline run that saved the same seed, and prints a table of the per-seed differences with their mean, standard deviation, standard error and how many seeds got better or worse. It also prints the baseline's own seed-to-seed std for scale. Pairing is by the seed stored in each checkpoint, so the order of the paths doesn't matter; a seed with no partner is named and left out, and checkpoints with no saved seed or a seed given twice are refused. `--pick both` is refused with it, since it needs one score per run. The pairing lives in a new `against()` function next to `compare()`.

**Tests.** Three new tests in `tests/test_seeds.py`: `against` pairs runs given in a different order from the baseline, gets the mean, std and standard error right (checked against the `statistics` module), takes the baseline's spread over the paired seeds only, and names unpaired seeds; a single pair prints no std, and the three error cases raise; and end to end, two tiny recipes (default and `--weight-decay 0.2`) on seeds 5 and 6 start from the same step-0 losses, `--baseline` scores the baseline at its last step like the runs, and a recipe against itself gives exactly +0.000 on every seed. 338 tests pass.

**The runs.** Seed 2 for both the default rotary cosine recipe and 0.2 on matrices only, side by side with one thread each (16.6 and 17.0 minutes). Both logs start from the same step-0 losses (4.2028 / 4.2004). My first try at scoring them through the cache, in the same two processes, crawled: each scoring process used two threads on the two cores, and after 17 minutes neither had finished, so I stopped them and scored the pair with `seeds.py --kv-cache --ckpts ... --baseline ...` in one process (4.1 minutes), then `--stride 1` (3.2 minutes).

| Seed | Default | 0.2 on matrices only | Difference | Through the cache: default | 0.2 | Difference |
|---|---|---|---|---|---|---|
| 1337 | 2.237 | 2.222 | -0.015 | 2.179 | 2.163 | -0.016 |
| 1 | 2.236 | 2.226 | -0.010 | 2.173 | 2.165 | -0.008 |
| 2 | 2.234 | 2.219 | -0.015 | 2.175 | 2.160 | -0.015 |
| Mean | 2.236 | 2.222 | -0.013 | 2.176 | 2.163 | -0.013 |

0.2 is better on all three seeds and all three scores, by 0.013 bits per character on average with a standard error of 0.002-0.003, so it's 5-8 standard errors from zero. The other thing three seeds showed: the default rotary cosine recipe's own seed-to-seed std is only 0.002-0.003 bits per character (2.237, 2.236, 2.234), far tighter than the 0.009-0.010 I measured on the learned-position model, which I'd been using as the yardstick. Against that, a 0.013 gain is clearly real. Pairing didn't shrink the noise here (the spread of the differences, 0.003-0.004, is about the same as the baseline's), because these runs already land so close together. The seed-2 model's weights look like the other two 0.2 runs: L2 norm 35.6 against 46.4 for the default, LayerNorm gains averaging 1.064. Everything is appended to `results/rope_wd02_eval.txt`.

**Decision and next.** 0.2 on matrices only earns the main checkpoint. Next is retraining `checkpoints/rope.pt` (seed 1337) with `--weight-decay 0.2`, rebuilding `docs/index.html` from it, and updating the numbers and tests that point at the current checkpoint.

## 2026-12-18: Validating sample script arguments and adding test coverage

sample.py had basic checks for top_p and negative temperature, but other parameters went unchecked. Negative token counts, zero or negative sample counts, non-positive top_k, negative seeds, and missing checkpoint files would either crash with Python tracebacks or produce confusing behaviour during execution.

I extracted argument validation into a validate_args helper and hooked it into parse_args and main. It now checks that tokens is non-negative, num_samples is at least 1, top_k is at least 1 when provided, seed is non-negative when provided, and that the checkpoint path points to an existing file. Invalid arguments raise clear errors through the argument parser with standard exit codes.

I also added tests/test_sample.py to cover sample.py. The tests verify argument parsing defaults and custom options, check all validation error conditions both directly and via CLI parsing, and test end-to-end sampling including multiple samples, seed reproducibility, greedy sampling consistency with and without the KV cache, and sampling with the learned-position checkpoint.

## 2026-12-17: Training seeds in parallel, and finishing the weight decay question

**Why.** Every sweep since the seed-to-seed check has been "two seeds side by side with one thread each", which I've been doing by hand: two `seeds.py` commands in two terminals with `OMP_NUM_THREADS=1`. The small model can't keep two cores busy on its own (one rotary cosine run took 11.5 minutes on both cores, two runs side by side on one core each took 16.5), so a pair in parallel finishes in about 16.5 minutes instead of 23. That's worth being a real option. I also still owed the weight decay split a second seed, and a try at 0.2.

**What changed.** `seeds.py --jobs N` trains up to N seeds at once. Each seed is still its own `train.py` process; a small thread pool in `seeds.py` only starts them and copies their output. `--threads` sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` for each `train.py`, and with `--jobs` it defaults to the cores divided between the jobs (`threads_per_job`, at least 1). Lines go to the terminal tagged `[seed N]` behind a lock so two runs never split each other's lines, and the log files are written without the tag, the same as a run on its own. The results table keeps the order the seeds were given. If one seed fails, the others are left to finish before the error is raised, so a broken seed doesn't throw away twenty minutes of the other run, and rerunning the command skips what finished. Without `--jobs` nothing changes: the seeds run one after another and the environment isn't touched. Giving the same seed twice is now refused, since both would train into the same folder.

**Tests.** Five new tests in `tests/test_seeds.py`: `threads_per_job` rounds down and never gives 0; `train_seed` sets the thread variables and tags printed lines but not the log, and leaves the environment alone by default (checked with a fake `Popen`); `--jobs 2 --threads 1` trains bit for bit the same weights as `--threads 1` one seed after the other, with tagged output, untagged logs and the table in seed order; a corrupt `resume.pt` makes seed 3 fail while seed 4 still trains to the end; and bad `--jobs`, `--threads` and repeated seeds are refused. 320 tests pass.

**Seed 1 of the split.** Same two runs as on 2026-12-14 (0.01 on matrices only, and `--weight-decay 0.1 --decay-all`), on seed 1, side by side with one thread each (19.6 minutes; the test suite shared the CPU for part of it):

| Weight decay | Seed 1 | Mean of both seeds | Mean, `--kv-cache` |
|---|---|---|---|
| 0.01 on everything (the default) | 2.236 | 2.237 | 2.176 |
| 0.01 on matrices only | 2.250 | 2.243 | 2.184 |
| 0.1 on everything | 2.232 | 2.232 | 2.170 |
| 0.1 on matrices only | 2.231 | 2.228 | 2.167 |

This doesn't agree with seed 1337. On seed 1, 0.1 on everything is as good as 0.1 on matrices only (within 0.003, and better on two of the three scores), even though its LayerNorm gains are squashed to 0.830 just like on seed 1337. So my explanation from the 14th, that the stronger decay only helps once LayerNorm is left alone, doesn't hold. The odd one is 0.01 on matrices only, 0.014-0.018 worse than the default on seed 1, when all it does differently is skip decaying 5,441 parameters at a tiny rate. Its weights barely differ from the default's (L2 norm 45.9, gains 1.030), so I read that as how much one run can move on its own, not as anything about weight decay. Over both seeds: the amount is what helps (0.005-0.006 from 0.01 to 0.1 on everything), and leaving biases and LayerNorm out adds 0.003-0.004 at 0.1, inside the noise.

**0.2 on matrices only.** The first real use of the new option: `python seeds.py --jobs 2 --seeds 1337 1 --kv-cache --out checkpoints/rope/wd02_cosine -- --config small --pos-emb rope --lr-schedule cosine --weight-decay 0.2 --max-iters 5000 --eval-interval 500`. Both seeds trained in 16.6 minutes, with one thread each, which I checked in `ps`. Then `seeds.py --stride 1` on both.

| Weight decay, matrices only | Seed 1337 | Seed 1 | Mean | Mean, `--stride 1` | Mean, `--kv-cache` |
|---|---|---|---|---|---|
| 0.01 on everything (the default) | 2.237 | 2.236 | 2.237 | 2.176 | 2.176 |
| 0.1 | 2.225 | 2.231 | 2.228 | 2.166 | 2.167 |
| 0.2 | 2.222 | 2.226 | 2.224 | 2.163 | 2.164 |

0.2 is the best recipe so far, on both seeds and all three scores: 0.012-0.013 bits per character better than the default on average. But it's only 0.003-0.004 past 0.1 (nothing at all through the cache on seed 1337), so the gain is flattening, and that last step is well inside the noise. The matrices end at an L2 norm of 35.5 (46.2 for `checkpoints/rope.pt`), the LayerNorm gains average 1.065-1.068, and the train/val gap is 0.201 and 0.215 nats, about where it was. Logs are in `results/rope_wd02_eval.txt`, and the seed-1 split is appended to `results/rope_wd_split_eval.txt`.

**Next.** 0.2 on matrices only is now 0.012 better than the main model over two seeds, which is a little more than one seed-to-seed standard deviation (about 0.01). A third seed for both the default and 0.2 (`--jobs 2` makes that one 17-minute pair plus one run) would tell me whether it's worth retraining `checkpoints/rope.pt` and rebuilding the demo.

## 2026-12-17: Validate temperature parameter in GPT.generate

**Why.** Calling `GPT.generate` or `GPT._sample` with a non-numeric temperature (such as a string, `None`, or boolean) failed downstream with obscure runtime errors during tensor division or comparison. Following earlier input validation on `idx`, `max_new_tokens`, `top_k`, and `top_p`, validating `temperature` upfront gives clear and immediate feedback.

**What changed.** Added type checking for `temperature` in `GPT.generate` and `GPT._sample`. The parameter must be a float or integer (excluding boolean types); any other type raises a `TypeError`. The existing non-negative check continues to raise `ValueError` for negative values.

**Tests.** Extended `test_temperature_validation` in `tests/test_model.py` to cover string, `None`, list, and boolean inputs on both `GPT.generate` and `GPT._sample`. All tests continue to pass.

## 2026-12-16: Validate prompt tensor in GPT.generate

**Why.** Calling `GPT.generate` with an invalid prompt tensor previously led to confusing PyTorch errors inside lower-level modules. Passing a Python list or 1D tensor crashed with indexing or shape unpacking errors, passing an empty sequence length caused an `IndexError` during logits slicing, and passing floating-point tensors failed deep inside `nn.Embedding`.

**What changed.** Added upfront validation for `idx` at the top of `GPT.generate`. The method now checks that `idx` is a `torch.Tensor` of integer dtype (`TypeError` otherwise), and that it is 2-dimensional with context length greater than zero (`ValueError` otherwise), providing clear, actionable error messages.

**Tests.** Added `test_generate_idx_validation` in `tests/test_model.py` covering non-tensor inputs, 1D and 3D tensors, empty contexts (T=0), and non-integer dtypes (float and bool), as well as verifying that int32 tensors work. All existing tests continue to pass.

## 2026-12-15: Validate sampling parameters in GPT.generate and _sample

**Why.** Passing non-positive values for `top_k` (such as 0 or negative integers) led to an unhelpful PyTorch `RuntimeError` inside `torch.topk` during generation, or failed silently if `max_new_tokens=0`. While `temperature` and `top_p` were already validated in `generate()`, `top_k` lacked parameter validation, and `_sample()` did not validate `top_p` upfront before sampling.

**What changed.** Added validation for `top_k` in both `GPT.generate()` and `GPT._sample()`, raising a `ValueError` with an informative error message when `top_k <= 0`. Also ensured `check_top_p(top_p)` runs at the top of `_sample()` alongside temperature and top-k validation.

**Tests.** Added `test_top_k_validation` and `test_top_p_validation` in `tests/test_model.py` verifying that invalid sampling arguments raise `ValueError` in both `GPT.generate()` and `GPT._sample()`. All existing tests continue to pass.

## 2026-12-14: Validate max_new_tokens in GPT.generate

**Why.** Calling `generate()` with a negative token count silently skipped generation and returned the input prompt unchanged because `range(max_new_tokens)` is empty for negative numbers. Passing invalid generation parameters like negative temperature or invalid `top_p` already raised explicit `ValueError` exceptions, so `max_new_tokens` was inconsistent in allowing negative values to pass quietly.

**What changed.** Added validation for `max_new_tokens` in `GPT.generate()`. If `max_new_tokens < 0`, it raises a `ValueError` with a clear message. Generating zero tokens remains allowed and returns the input sequence directly without doing any forward passes.

**Tests.** Added `test_max_new_tokens_validation` in `tests/test_model.py` verifying that negative counts raise a `ValueError` and that generating zero tokens returns the input sequence unchanged. All existing tests continue to pass.

## 2026-12-14: Which half of the weight decay change helped?

**Why.** Two days ago `--weight-decay 0.1` came out a little better on both seeds (0.009 bits per character on average), but it changed two things at once: the amount of decay went from 0.01 to 0.1, and the biases and LayerNorm stopped being decayed at all. I wanted to know which of those did the work before deciding whether it's worth putting into the main recipe.

**What changed.** New `train.py --decay-all` flag. Together with `--weight-decay N` it puts every parameter back into one AdamW group decayed by N, biases and LayerNorm included, which is the shape of the default optimizer with a different amount. So `--weight-decay 0.1 --decay-all` is "the new amount, the old split", and plain `--weight-decay 0.01` is "the old amount, the new split". `--weight-decay 0.01 --decay-all` is exactly the default optimizer, which a test checks step for step. On its own `--decay-all` is refused, since the default already decays everything. The flag is saved in the checkpoint as `decay_all` and is one of the settings `--resume` compares, with resume files from before today read as `decay_all=False`.

**The runs.** Seed 1337 only, since that's where the full change helped most (0.016 vs 0.003 on seed 1). Both ran through `seeds.py --kv-cache` side by side with one thread each, the same setup as the earlier sweeps, and took 16.5 minutes each. Then `seeds.py --stride 1` on both. Bits per character of the last step on the full validation split:

| Weight decay | Default | `--stride 1` | `--kv-cache` |
|---|---|---|---|
| 0.01 on everything (the default) | 2.237 | 2.178 | 2.179 |
| 0.01 on matrices only | 2.236 | 2.175 | 2.176 |
| 0.1 on everything | 2.232 | 2.171 | 2.172 |
| 0.1 on matrices only | 2.225 | 2.162 | 2.163 |

Leaving biases and LayerNorm out at the old amount barely moved anything (0.001-0.003). Raising the amount on everything got about a third of the full gain (0.005-0.007). Only the two together got all of it (0.012-0.016). The weights explain why: with 0.1 on everything the average LayerNorm gain drops to 0.829, against 1.003 at the default and 1.046 when the gains are left alone, so the stronger decay is also squashing the normalisation. At 0.01 the pull on the gains is too weak for excluding them to matter. The weight matrices end up at an L2 norm of 41.8 with 0.1 on everything, close to the 40.5 of the matrices-only run, so both runs shrink the matrices about the same and the difference between them comes from the gains. This is a single seed, and every gap in the table is smaller than the seed-to-seed spread (about 0.01), so I'm treating it as a likely explanation, not a proven one. Logs and weight statistics are in `results/rope_wd_split_eval.txt`.

**Tests.** Added five tests to `tests/test_weight_decay.py`: `--weight-decay 0.01 --decay-all` trains bit for bit like the default optimizer; with a zero gradient one step multiplies every parameter, LayerNorm gains and biases included, by (1 - lr x decay); `decay_all` without an amount raises; old resume settings without `decay_all` still match; and `train.py --decay-all` prints the right count, saves the flag and gives different LayerNorm weights from the matrices-only run, and refuses to run without `--weight-decay`. `tests/test_resume.py` also checks that `--resume` refuses a changed `decay_all`. I checked that three of the new tests fail if `--decay-all` quietly falls back to the two-group optimizer. All 311 tests pass.

**Next.** Run seed 1 for both halves too, so the split rests on two seeds like the original comparison, and try 0.2 on matrices only to see if more decay keeps helping.

## 2026-12-13: Support greedy decoding via argmax when temperature is 0

Sampling with `--temperature 0` in `sample.py` or `model.generate()` previously divided logits by zero before the softmax step. In autoregressive language generation, temperature 0 represents greedy decoding, where the model deterministically picks the highest-logit token at each position instead of sampling.

`GPT._sample` now checks if temperature is zero and returns `torch.argmax(logits, dim=-1, keepdim=True)` directly. Negative temperatures now raise a `ValueError` in both `_sample` and at the start of `generate`. The CLI argument description in `sample.py` was updated to document temperature 0 as greedy decoding, and invalid negative inputs are rejected cleanly by the argument parser.

Added unit tests in `tests/test_model.py` covering greedy decoding with float 0.0 and integer 0, deterministic repeat generation, agreement with manual step-by-step argmax, KV cache compatibility, and validation of negative temperatures.

## 2026-12-12: Weight decay on the weight matrices only

**Why.** The optimizer line in `train.py` had never been looked at: `torch.optim.AdamW(model.parameters(), lr=...)`, which means PyTorch's default weight decay of 0.01 on every parameter, including the LayerNorm gains and all the biases. GPT-2 and nanoGPT use a much stronger decay (0.1) but only on the weight matrices. The small model also still has a clear gap between train and validation loss (about 0.21 nats at the end), so regularising the matrices harder seemed worth one more cheap CPU check before the GPU run.

**What changed.** New `--weight-decay N` option. `decay_groups(model)` splits the parameters by shape: everything with 2 or more dimensions (Linear weights and embedding tables, 803,072 parameters in the small rotary model) goes in the decayed group, and the 1-D ones (biases, LayerNorm gains and shifts, 5,441 parameters) go in a group with decay 0. Decaying a LayerNorm gain pulls it towards 0, which fights the normalisation instead of regularising anything. `make_optimizer` builds AdamW from those two groups, or, without the option, exactly the old single-group optimizer, so every committed checkpoint and earlier result is still reproducible. The value is saved in each checkpoint as `weight_decay`, printed at the start of the run, and is part of the settings `--resume` compares. A tied embedding/output matrix is listed once by `named_parameters()`, so it isn't decayed twice.

**The runs.** `python seeds.py --seeds 1337 --kv-cache --out checkpoints/rope/wd_cosine -- --config small --pos-emb rope --lr-schedule cosine --weight-decay 0.1 --max-iters 5000 --eval-interval 500`, and the same for seed 1, side by side with one thread each like the earlier sweeps (19.5 minutes each; the test suite shared the CPU for the first few minutes). Then `seeds.py --stride 1` on both (3.3 minutes). Bits per character of the last step on the full validation split:

| Seed | Weight decay | Default | `--stride 1` | `--kv-cache` |
|---|---|---|---|---|
| 1337 | 0.01 on everything | 2.237 | 2.178 | 2.179 |
| 1337 | 0.1 on matrices only | 2.225 | 2.162 | 2.163 |
| 1 | 0.01 on everything | 2.236 | 2.173 | 2.173 |
| 1 | 0.1 on matrices only | 2.231 | 2.170 | 2.171 |

Better on both seeds and all three scores: 0.012-0.016 bits per character on seed 1337 and 0.002-0.005 on seed 1, about 0.009 on average. That's the first change since the schedule that helped on every run, but the average is still just under one seed-to-seed standard deviation (about 0.01), so I'm calling it a small, consistent gain, not a proven one. Compared with `checkpoints/rope.pt` (the same recipe and seed without it), the seed-1337 model's weight matrices are 12% smaller in L2 norm (40.5 against 46.2) and its LayerNorm gains average 1.046 instead of 1.003. I expected the train/val gap to shrink, but train loss went down a little too (1.3374 against 1.3403), so the gap only moved from 0.209 to 0.203 nats. The gradient norm at the end was about 0.1 higher. These runs change both the amount of decay and which parameters get it, so I can't say yet which part did the work. Everything is in `results/rope_wd_eval.txt`.

I didn't swap the main checkpoint. A 0.009 gain over two seeds isn't enough to justify rebuilding the demo and redoing every number the README quotes for the main model.

**Tests.** New `tests/test_weight_decay.py`: the groups cover every parameter exactly once, with 803,072 decayed and 5,441 not in the small rotary model (both position types are checked, and the learned position table is decayed); a tied matrix appears once; the default optimizer has one group at 0.01 and trains step for step exactly like the old line; with a zero gradient, one step multiplies every matrix by exactly (1 - lr x decay) and leaves biases and LayerNorm untouched; and `train.py` prints the split and saves `weight_decay` in the checkpoint. `tests/test_resume.py` now also resumes a rotary run with `--weight-decay 0.1` and checks it ends bit for bit like an uninterrupted one, and refuses to resume with a different decay. I checked the new tests fail if `decay_groups` puts every parameter in the decayed group. All 304 tests pass.

**Next.** Separate the two parts: train with 0.1 on everything, and with 0.01 on matrices only, to see which one gave the gain, and maybe try 0.2 if it was the amount.

## 2026-12-11: Weight tying on the rotary + cosine recipe

**Why.** Weight tying was the one idea I'd tried that didn't help, but I only tried it on the learned-position model. The main model has since changed twice (rotary positions, then warmup + cosine decay), so it was worth checking whether tying behaves differently on the recipe that's actually in use, before spending GPU time on anything bigger.

**The runs.** `python seeds.py --seeds 1337 --kv-cache --out checkpoints/rope/tied_cosine -- --config small --pos-emb rope --lr-schedule cosine --tie-weights --max-iters 5000 --eval-interval 500`, and the same for seed 1, side by side with one thread each, the same setup as the untied runs on 2026-12-10. Both took 19.5 minutes. Then `seeds.py --stride 1` on both checkpoints (3.6 minutes). Bits per character of the last step on the full validation split:

| Seed | Weights | Default | `--stride 1` | `--kv-cache` |
|---|---|---|---|---|
| 1337 | separate | 2.237 | 2.178 | 2.179 |
| 1337 | tied | 2.233 | 2.174 | 2.175 |
| 1 | separate | 2.236 | 2.173 | 2.173 |
| 1 | tied | 2.251 | 2.191 | 2.191 |

Tying was 0.004 better on seed 1337 and 0.015-0.018 worse on seed 1, so the mean is 0.006-0.007 worse depending on how it's scored. That's under one seed-to-seed standard deviation (about 0.01), so the honest reading is "no gain", the same as on the learned model, where it was 0.010 worse on one seed. The train loss estimates at step 5,000 were almost identical (1.3403 vs 1.3429 on seed 1337, 1.3318 vs 1.3321 on seed 1), so sharing the matrix neither reduced overfitting nor cost obvious capacity here. It saves 8,320 parameters (1%), which doesn't matter at this size. The main checkpoint stays untied. Everything, including both training logs, is in `results/rope_tied_eval.txt`.

**Tests.** Nothing covered tying and rotary positions together, so I added two tests to `tests/test_weight_tying.py`: the parameter count of a tied rotary `small` model is exactly 808,513 - 65 x 128 = 800,193 with no position table, and the browser engine runs a tied rotary model with the same whole-window logits and the same sliding-session probabilities as PyTorch over 30 tokens. I checked the engine test fails if the engine scores with a slightly scaled copy of the embedding instead of the embedding itself. All 297 tests pass.

**Next.** Every CPU-sized idea on the list has now been tried on the main recipe. The remaining roadmap item is the `full` config on a Colab T4, which needs a GPU.

## 2026-12-10: The warmup + cosine rotary model becomes the main model

**Why.** This morning's two-seed sweep showed warmup and cosine decay help the rotary model by about 0.035 bits per character through the cache, which is exactly how the demo writes. The main checkpoint and the demo were still the constant-rate model, so the better recipe wasn't reaching anything people actually use.

**What changed.** I retrained seed 1337 with the cosine recipe on both cores: `python train.py --config small --pos-emb rope --lr-schedule cosine --max-iters 5000 --eval-interval 500`. It took 11.5 minutes and picked step 5,000 (val loss 1.5482). On the full validation split it scored 2.237 bits per character with loss 1.5509, against 1.5507 for the one-thread run in the sweep, so running on two threads only moves the fourth decimal. That checkpoint is now `checkpoints/rope.pt`, so `sample.py`, `app.py` and `docs/index.html` use it without any code changes. I rebuilt `docs/index.html` with `python export_web.py`. Only the weights, the saved loss, the training row ("11 min" instead of "13 min") and the sample shown on load changed. The sample was meant to change, since the weights are new.

**The numbers.** All on the full validation split, in bits per character (`results/train_log_rope_cosine.txt`):

| | Learned (`ckpt.pt`) | Rotary, constant (old main) | Rotary, cosine (new main) |
|---|---|---|---|
| Back-to-back windows (default) | 2.327 | 2.263 | 2.237 |
| Through the cache (`--kv-cache`) | 2.272 | 2.198 | 2.178 |

Scored the way the page writes, the new main model is 0.020 bits per character better than the one it replaces and 0.094 better than the learned model. I didn't keep the constant-rate checkpoint in git. Its numbers and training log are still in `results/rope_demo_eval.txt` and `results/train_log_rope.txt`, and the learned model stays as the baseline at `checkpoints/ckpt.pt`.

**The rest.** The README's results table, quick start command, sample (`--tokens 600 --kv-cache --seed 1337`, cut at the last whole speech), hyperparameter table, project structure and roadmap now describe the cosine model. I retook the screenshot from the rebuilt page in headless Chromium (1440 x 900 at 1.5x, seeded `Math.random`, 600 characters written at normal speed) and it had no page errors.

**Tests.** `tests/test_main_checkpoint.py` now checks the main checkpoint was trained with the cosine schedule (100 warmup steps, 1e-3 peak, no clipping) and beats the learned model by more than 0.07 bits per character on the full split (up from 0.04). The existing tests already cover the rest against the new file: the byte-for-byte rebuild of `docs/index.html`, the page's float16 weights matching PyTorch's logits and sliding-cache probabilities, and the saved full-split score matching `evaluate.py`.

One test broke, and it was the test that was wrong. `test_sample_script_takes_the_cache_flag` expected `sample.py --kv-cache` to write different text from the plain run after the first 64 characters. That only holds for the learned model, whose cache restarts from the newest half window. The rotary model's cache slides and keeps the same 64 characters as the plain run, so the two texts can match, and with the new weights and seed 3 they do for all 200 characters. It only passed since 2026-12-07 because the old weights happened to diverge. I pinned it to `checkpoints/ckpt.pt`, the model it describes, and added a separate check that the default rotary model runs with `--kv-cache` and agrees on the first window. All 295 tests pass.

**Next.** On the CPU side, the main model now uses everything that has helped so far. Weight tying didn't help the learned model, but it hasn't been tried with rotary positions and the schedule together. That's a cheap check before the GPU run.

## 2026-12-10: Warmup and cosine decay on the rotary model

**Why.** The main model is now the rotary one, but it was trained with a constant learning rate. Warmup and cosine decay took about 0.04 bits per character off the learned-position model, and the open question from last time was whether that gain still shows up on top of rotary positions or whether the two changes fix the same thing.

**What changed.** `seeds.py` has a new `--kv-cache` option. It scores every run of a sweep one token at a time through the model's key/value cache, the same as `evaluate.py --kv-cache`, which for a rotary model is the sliding window the demo writes with. Until now the sweep script could only score in windows, so getting the cached number for a set of runs meant running `evaluate.py` separately on each one. It can't be combined with `--stride`, for the same reason as in `evaluate.py`.

**The runs.** `python seeds.py --seeds 1337 --out checkpoints/rope/cosine -- --config small --pos-emb rope --lr-schedule cosine --max-iters 5000 --eval-interval 500`, and the same for seed 1, the two side by side with one thread each, like the constant-rate rotary runs on 2026-12-04. Both took about 21 minutes (the test suite shared the CPU for the first few). Bits per character of the last step on the full validation split:

| Seed | Rotary, constant | Rotary, cosine | `--stride 1`, constant | `--stride 1`, cosine | `--kv-cache`, constant | `--kv-cache`, cosine |
|---|---|---|---|---|---|---|
| 1337 | 2.263 | 2.237 | 2.198 | 2.178 | 2.198 | 2.179 |
| 1 | 2.285 | 2.236 | 2.222 | 2.173 | 2.223 | 2.173 |

The schedule helps on both seeds and all three ways of scoring: 0.038 bits per character on average on the default score and 0.035 through the cache. On the same two seeds it gave the learned model 0.043, so the gain is about the same size with either kind of position. Both changes together take 0.076 bits off the learned constant-rate model; their separate gains add up to 0.081, and the difference is far smaller than the seed noise, so I can't see any overlap between them. One thing I didn't expect: the two cosine runs finished almost level (2.237 and 2.236), where the constant-rate pair was 0.022 apart. Two seeds can't say whether the schedule really makes runs more consistent, though. Through the cache the cosine runs score the same as with a full window (to 0.001), like the constant-rate ones did. Everything is in `results/rope_cosine_eval.txt`.

I didn't swap the main checkpoint. A cosine-trained `checkpoints/rope.pt` would mean rebuilding `docs/index.html`, retaking the screenshot and updating every number the README quotes for the main model, which is its own change.

**Tests.** A new test in `tests/test_seeds.py` trains a tiny rotary model through `seeds.py --kv-cache` and checks the table shows exactly the loss and bits per character `evaluate_text(..., kv_cache=True)` gives for that checkpoint, that this differs from the windowed score (so the test can tell the two apart), and that `--kv-cache` with `--stride` is refused. I checked it fails if `seeds.py` drops the option on the way to `evaluate_text`.

**Next.** Make a warmup + cosine rotary model the main checkpoint and rebuild the demo from it, since it is about 0.02-0.05 bits per character better on what the page does.

## 2026-12-07: The rotary model becomes the main model

**Why.** Yesterday's comparison settled it: scored the way the demo actually writes, the rotary model is 0.074 bits per character better than the learned-position one, and it is slightly smaller. The only thing stopping the swap was that its checkpoint wasn't in git, while `sample.py`, `app.py`, `export_web.py` and a lot of tests all load `checkpoints/ckpt.pt`. This was the last open RoPE item on the roadmap.

**What changed.** I retrained the rotary model with yesterday's command (`python train.py --config small --pos-emb rope --max-iters 5000 --eval-interval 500`, seed 1337, both cores). Every logged loss came out the same as yesterday's run to the fourth decimal, ending at val loss 1.5685 at step 5,000 and 2.263 bits per character on the full validation split; it took 13.2 minutes. It's committed as `checkpoints/rope.pt` (3.25 MB), and it is now the default for `sample.py`, `app.py` and `export_web.py`. I kept the learned-position model where it was, at `checkpoints/ckpt.pt`, instead of renaming it: nearly every table in the README was measured against it, `evaluate.py` still scores it by default, and the tests for the old per-head weight layout need a checkpoint saved that way.

The pages moved around to match. `docs/index.html` is rebuilt from `checkpoints/rope.pt`, and it came out byte for byte the same as yesterday's `docs/rope.html`, which is a good sign the retrain really reproduced the old weights. The old main page is now `docs/learned.html`, rebuilt from `checkpoints/ckpt.pt`, and that is byte for byte the old `docs/index.html`. Keeping a second 2.2 MB copy of the same model as `docs/rope.html` made no sense, so it is now a short page that redirects to `index.html`, so old links still work. In `export_web.py`, `COMMITTED_CKPT` became `DEFAULT_CKPT` (the rotary model) and `LEARNED_CKPT`, since "committed" no longer says which one.

In the README the results table now has both models, the Quick start says which checkpoint is which, the sample is a new one from the rotary model (`sample.py --prompt "ROMEO:" --temperature 0.8 --tokens 300 --kv-cache --seed 1337`, cut at the last whole speech), and every place that said "the committed model" about a learned-position number now says which checkpoint it was. The screenshot is retaken from the new page (headless Chromium, 1440 x 900, a seeded `Math.random`, 600 characters written), with no page errors.

**Checking it.** I reran `python evaluate.py --kv-cache checkpoints/ckpt.pt checkpoints/rope.pt` on the committed files: 2.272 against 2.198 bits per character, the same as yesterday, so the 0.074 gap the swap was based on holds for the checkpoint that is actually in git. `sample.py`, `app.py` and the rebuilt page all load it without changes to `model.py` or `web/engine.js`.

**Tests.** New `tests/test_main_checkpoint.py`: `checkpoints/rope.pt` is a 65-character rotary model with 808,513 parameters and no position table that loads with strict key checking, trained for 5,000 steps with the last step kept; `app.py` and `export_web.py` default to it and `sample.py` loads it; the full-split score `train.py` saved in it is exactly what `evaluate.py` gives; and it beats the learned checkpoint on the full split by more than 0.04 bits per character. The byte-for-byte rebuild test now runs twice, once for each page and checkpoint. The tests that checked the published `docs/rope.html` now check `docs/index.html` instead (rotary config, no position table, 808,513 parameters in the spec table, the same step and loss as the checkpoint, and its float16 weights running in the engine with the same logits and sliding-session probabilities as PyTorch), and a new one checks that `docs/rope.html` redirects. The app's description test now expects "0.81M". All 293 tests pass.

**Next.** On the CPU side, the main model is now a constant-rate rotary model. Warmup and cosine decay took about 0.04 bits per character off the learned model, so training the rotary one with `--lr-schedule cosine` over a couple of seeds would show whether the two gains add up.

## 2026-12-06: A demo page for the rotary-position model

**Why.** Yesterday the browser engine learned to rotate queries and keys, but the only RoPE checkpoint I had was a 3,000-step one used for checking, so no page actually ran a rotary model. The next step I'd written down was to train one for the same 5,000 steps as the committed model, publish it as its own page, and then decide whether it should take over the main page.

**What changed.** I trained `python train.py --config small --pos-emb rope --max-iters 5000 --eval-interval 500 --out checkpoints/rope/demo` (seed 1337, both cores, 12.9 minutes). It picked step 5,000 (val loss 1.5685) and scored 2.263 bits per character on the full validation split, the same as the seed-1337 rotary run on 2026-12-04, which was trained on one thread; the loss differs only in the fourth decimal (1.5687 against 1.5683). Then `python export_web.py --ckpt checkpoints/rope/demo/ckpt.pt --out docs/rope.html`. No code changes were needed for the export: the spec table says "4 layers, 4 heads, 128-wide, rotary positions", 808,513 parameters, and "5,000 steps, 13 min, 2-core CPU" from what `train.py` saved. The page is 2.2 MB, like `docs/index.html`, and `docs/index.html` itself didn't change. Its sample on load starts "ROMEO: Have you more of a word." and then moves on to Henry Bolingbroke.

**The numbers that decide it.** Both models on the full validation split, in bits per character (`results/rope_demo_eval.txt`):

| | Committed (learned) | `docs/rope.html` (rotary) |
|---|---|---|
| Back-to-back windows (default) | 2.327 | 2.263 |
| Full window for every prediction (`--stride 1`) | 2.281 | 2.198 |
| Through the cache (`--kv-cache`) | 2.272 | 2.198 |

The last row is the one that matters for a demo, because it scores the text exactly the way the page writes: the learned page restarts from the newest 32 characters every 32, and the rotary page slides and always has 64. There the rotary model is 0.074 bits per character (3.3%) better. That's bigger than the 0.049 average gap over two seeds on 2026-12-04, partly because the committed checkpoint is a slightly weaker learned run than the side-by-side ones were.

**Checking the page.** In headless Chromium at phone width (390 px), I loaded `docs/index.html` and `docs/rope.html` with the same seeded `Math.random`, stepped each 90 characters with "Next letter", and checked for page errors and horizontal scroll. Neither page had errors or scrolled sideways, and both drew all 64 attention cells after 90 steps. That check can't tell sliding from restarting, so the sliding itself is covered by the tests below.

**Tests.** Two new tests in `tests/test_web_rope.py`. The first checks that the published `docs/rope.html` contains today's `web/engine.js`, `web/tokenizer.js` and page script, is a 65-character model with `pos_emb: "rope"`, a 64-character window and no position table, names rotary positions in its spec table, and shows whole speeches after `ROMEO:`. The second decodes the page's own float16 weights into a PyTorch model and runs the engine on them: the logits after 64 characters of Romeo match PyTorch to 1e-4, and a writing session fed 98 characters, so it slides 34 times, gives the same probabilities as `next_logits` with its sliding cache to 1e-5 at every step. Like the Malay page, the checkpoint isn't in git, so these check the built page rather than rebuilding it. All 287 tests pass.

**Decision.** The rotary model should become the main page's model: it is better on exactly what the page does, and slightly smaller. But I didn't swap it today, because `docs/index.html` is rebuilt from `checkpoints/ckpt.pt`, which is also what `sample.py`, `app.py` and several tests load by default (one test checks the page rebuilds byte for byte). Swapping means committing a new checkpoint and updating the README's results, screenshot and the numbers that quote the committed model, which is its own change. For now the rotary model has its own page and the swap is on the roadmap.

**Next.** Commit the rotary checkpoint and make it the default for `sample.py`, `app.py` and `docs/index.html`, keeping the learned one loadable for the comparisons that use it.

## 2026-12-05: Rotary positions in the browser engine

**Why.** Yesterday's rotary models only ran in PyTorch. `export_web.py` refused them because `web/engine.js` only knew how to add a learned position vector, so the demo couldn't use the model that scored better, or its cache that slides instead of restarting. This was the next step on the roadmap.

**What changed.** `web/engine.js` reads `config.pos_emb` from the page. For `"rope"` it adds no position vector, and inside every attention head it turns each pair of the query and key by `p * 10000^(-2i/HS)`, the same angles as `rope_tables` in `model.py` (`ropeAngles` and `rotate`). I didn't copy PyTorch's way of doing it exactly. `model.py` caches keys unrotated and turns every cached key for its place in the window on each step, which is part of why its cached sampling was slower. The engine instead turns each query and key once, by its position in the whole text, and caches the key already turned. A query at p and a key at p - d still meet at an angle of d times the pair's frequency, so the scores are the same, and sliding the window just means dropping the oldest key and value. When the window is full, `step()` does that before feeding the next token, and the page's writing session keeps the last 64 tokens in its attention view instead of falling back to 32. Learned-position models go down the old path untouched, and stepping one past the window now throws instead of reading off the end of the table.

`export_web.py` no longer refuses RoPE checkpoints. It writes `pos_emb: "rope"` into the page's config (learned pages still leave it out, so they don't change), there is no position table to ship, and the spec table's architecture row says "rotary positions" ("kedudukan berputar (RoPE)" on the Malay page). `docs/index.html` was rebuilt and is byte for byte the old page apart from the new engine source. `docs/bpe.html` and `docs/malay.html` got the new engine swapped in the same way, since their checkpoints aren't in git; I checked that replacing the old engine text with the new one is the only difference in all three.

**Checking it.** I retrained a RoPE model with `python train.py --config small --pos-emb rope` (the preset's 3,000 steps, 2.331 bits per character on the full validation split; the wall time doesn't mean anything because the test suite was running alongside it). On that checkpoint, with the page's float16 weights, the engine's logits after 64 characters of validation text match PyTorch to 5e-6, and a writing session fed 300 characters matches `model.next_logits` with its sliding cache to 1.3e-6 in probability at every step, with a full 64-character window from character 64 on. The committed learned checkpoint matches to 7e-7 through the same 300 characters, with its window dropping back to 32 as before. In headless Chromium the old and new `docs/index.html` gave identical text, status, guesses and attention cells over 90 seeded single steps, and a page exported from the RoPE checkpoint ran with no errors and kept all 64 attention cells lit after 90 steps.

**Speed (Node 22, 2-core CPU, 1,000 tokens, best of 8, three runs).** The RoPE session takes 1.30-1.36 ms per token against 1.47-1.82 ms for the learned model. The rotation itself is cheap (HS/2 sines and cosines per token, shared by every layer and head); the learned model loses time re-priming 32 characters every 32 characters, which the sliding window never does.

**Tests.** New `tests/test_web_rope.py` (9 tests): the export marks a RoPE blob and ships no position table; the engine's logits match PyTorch from 1 token to a full window, for character and BPE models; a session through 40 tokens of a 12-token window gives the same probabilities as the PyTorch sliding cache at every step, and its attention view always shows `min(n, 12)` tokens with weights adding up to 1; after 600 tokens (50 windows) it still matches, so rotating by ever-growing positions doesn't drift; the learned session still restarts on half the window; an unknown `pos_emb` is refused; both pages' spec tables name rotary positions only for RoPE models; and `export_web.py` writes a RoPE page. `tests/run_engine.js` now also reports what the session's attention view shows after each token. The old test that the exporter refuses a RoPE checkpoint is gone. To make sure the tests can catch mistakes, I broke the engine three ways by hand (not rotating queries, rotating by window slot without turning cached keys again, not dropping the oldest value) and each made 3-4 of the new tests fail. All 285 tests pass.

**Next.** Train a RoPE model for the same 5,000 steps as the committed one and publish it as its own demo page, then decide whether it should replace the learned model on the main page.

## 2026-12-04: Rotary position embeddings, and a key/value cache that slides

**Why.** Everything left on the roadmap needs a GPU, so I went back to the model itself. Two things in this repo pointed at the position embeddings. The context-length breakdowns showed the character model gets nothing from the far half of its 64-character window. And the key/value cache can't slide when the window fills, because each learned position vector is baked into every cached key and value, so it restarts from the newest half instead. Rotary position embeddings (RoPE, from the RoFormer paper) fix the second problem by design and might help with the first.

**What changed.** `GPTConfig` has a new `pos_emb` field, `"learned"` by default, and `train.py --pos-emb rope` sets it to `"rope"`. A RoPE model has no position table. Instead, inside every attention layer, each head's queries and keys (`(B, nh, T, H)`) are split into `H/2` pairs and pair `i` at position `p` is rotated by `p * 10000^(-2i/H)` radians (`rope_tables` and `apply_rope` in `model.py`). When a rotated query meets a rotated key, the two rotations combine into one rotation by the distance between them, so attention only sees how far apart two characters are. The `small` model loses its 8,192-number position table (808,513 parameters). The cache stores keys before they are rotated, and each step rotates every cached key for its current place in the window. So when the window is full, `next_logits` drops the oldest position and slides one token along instead of restarting. The learned path is untouched: the same config draws the same starting weights, both learned runs today reproduced their earlier logs to the last digit, and `docs/index.html` rebuilds byte for byte (`export_web.py` leaves `pos_emb` out of the page's config for learned models, and refuses a RoPE checkpoint, since `web/engine.js` doesn't rotate yet).

A sliding cache isn't quite the same as rerunning the last 64 characters from scratch: from the second layer up, a cached key was computed when its character could still see text that has since left the window. To measure that, `evaluate.py --kv-cache` scores the validation split one token at a time through `next_logits`, so every character is predicted from exactly what cached sampling would see. On the committed checkpoint it gives 2.272 bits per character, the same number I worked out for the half-window rule back on 2026-11-20 by a different route.

**Numbers.** `small` config, 5,000 steps, constant learning rate, two seeds, learned and rotary trained side by side with one thread each on the 2-core CPU. Bits per character of the last step on the full validation split:

| Seed | Positions | Back-to-back windows | `--stride 1` (full window) | `--kv-cache` |
|---|---|---|---|---|
| 1337 | learned | 2.319 | 2.278 | 2.265 |
| 1337 | rotary | 2.263 | 2.198 | 2.198 |
| 1 | learned | 2.305 | 2.273 | 2.253 |
| 1 | rotary | 2.285 | 2.222 | 2.223 |

Rotary wins on both seeds and all three ways of scoring: 0.038 bits per character (1.6%) on the default score and 0.066 (2.9%) when every prediction gets a full window. The gap between seeds is big (0.056 against 0.020 on the default score), so two seeds only give a rough size. `--by-context chars` shows where it comes from: the rotary models are 0.03-0.06 bits worse with only 2-4 characters of context and 0.03-0.07 better from 17 characters on, exactly the part of the window the learned model wasn't using. I think a learned position vector tells the model it is at the very start of a window, which a rotation can't, since it only encodes distances. Through the cache, the rotary model scores the same as with a full window (2.198 and 2.223 against 2.198 and 2.222), so the old history left in deeper layers neither helps nor hurts, and cached sampling now gets a full window on every character. The cost is speed on this CPU: training took 10-13% longer (19.6 against 17.8 minutes, 15.6 against 13.8), and cached sampling is 0.92 against 0.76 ms per token, because every step rotates all 64 cached keys again. Everything is in `results/rope_eval.txt`.

**Tests.** New `tests/test_rope.py` (18 tests). The rotation keeps every vector's length, leaves position 0 alone and turns each pair at its own frequency (checked against complex multiplication). A query and key score the same when both move by the same amount. A RoPE model has no position table, nothing extra in its state dict, is causal and still tells "ab" from "ba". Feeding the cache in pieces matches one forward pass. The main one: step by step, the sliding cache gives the logits of banded sliding-window attention, built as an ordinary forward pass over the whole text with the same weights in a model whose mask is cut to a 16-token band. A second test checks that with two layers the sliding cache is *not* the same as a fresh pass over the last window (and with one layer it is). `evaluate.py --kv-cache` matches both references, equals the normal score while the text fits in one window, and refuses `--stride`, `--window` and `--by-context`. The learned cache still restarts on half the window, old resume files count as learned, `export_web.py` refuses a RoPE checkpoint, and `train.py --pos-emb rope` trains, saves and samples end to end. Rotating new queries from position 0 instead of their place in the window makes 5 of them fail, which I checked. All 277 tests pass.

**Next.** Port the rotation to `web/engine.js` (rotate q and k per head, and slide the session's cache instead of restarting it), then retrain a RoPE checkpoint for the demo.

## 2026-12-03: The Malay model in the browser, in Bahasa Melayu

**Why.** This morning's Malay models only existed as numbers in a table. The last open roadmap item that fits on this machine was putting the Malay BPE model in the browser demo, and a Malay model on a page that talks about Shakespeare and "the plays" would be odd, so the page had to speak Malay too.

**What changed.** Every word on the demo page used to be written straight into `web/template.html` or its script, in English. Now the template only has placeholders, and a new `wording.py` fills them in, with one set of words per page: `shakespeare` (English, exactly what the page said before) and `malay` (Bahasa Melayu). `export_web.py` still measures the checkpoint (context, vocabulary, parameters, bits per character) and passes the numbers to the page's wording as a `PageFacts`, and `--page malay` picks the Malay one. That covers the visible text, the page title and description, the example openings, and also everything the script shows while it runs: status messages, the "newline" and "space" labels in the guesses panel, the sampling settings in the sheet title, and the screen-reader labels. Those go to the script as one `UI` object. Speaker names like `ROMEO:` only get their special style on the Shakespeare page. Each page also sets its own default prompt, its training text (for bits per character) and where the sample shown on load ends. A play still ends on a complete speech, and prose ends on a complete sentence at the end of its first article, never inside a number like 3.5. The "saved at" step in the spec table now comes from the checkpoint instead of always reading 4,500 until the script loads. The Malay page credits Malay Wikipedia under CC BY-SA in its footer.

**One thing I hit.** My first Malay openings ended in a space ("Kuala Lumpur ialah "), and the model's first guesses looked random: `Y` 6.7%, `ak` 6.3%, `an` 6.0%. BPE tokens carry their leading space (` sebuah`, ` meng`), so a prompt that ends in a lone space tells the model a new word has already started. Without the space the top guesses are ` seb` (12.5%) and ` s` (11.7%). So no Malay opening ends in a space now, and there's a test for it.

**The model.** Its checkpoint isn't in git, so I rebuilt `data/malay.txt` (same sha256 as this morning) and retrained the BPE model with the same command. On two threads this time instead of one, it took 12.9 minutes, picked step 4,000 (val loss 3.1737), and scores 2.122 bits per character on the full validation split, against 2.124 at step 4,500 this morning. The early losses match to three or four digits and then drift, which I put down to the different thread count changing the order of floating-point sums. The last step scored 2.132. The log is in `results/train_log_malay_bpe_demo.txt`, and the page is `docs/malay.html` (2.5 MB). Its sample on load is mostly real Malay words with no sense, as expected: "Kuala Lumpur ialah hari ini. Dalam bahasa utama iaitu sebuah sekolah ...".

**Checking it.** `docs/index.html` has the same weights and the same sample as before, and its markup is identical except for the apostrophe in "model's" on the guesses panel, which now matches the curly one the script was already writing there once you touched a slider. To check the behaviour rather than just the text, I drove the old page and the new one in headless Chromium with the same seeded `Math.random` (load, a chip, 12 single steps, top-p 0.8, picking a guess, writing 300 characters fast, typing a tab, starting over). The visible text, status, sheet title and every guess's aria-label came out the same at every step, apart from that apostrophe, with no page errors. The Malay page went through the same run in Malay with no errors, and a phone-width screenshot (390 px) has no horizontal scroll. I didn't rebuild `docs/bpe.html`: its checkpoint isn't in git either, and its visible text would be unchanged.

**Tests.** `tests/test_export.py` grew from 5 to 15 tests. Every placeholder is filled for both pages and both tokenizers. Both pages give the script the same set of strings, covering every `UI.name` it reads. The Malay page has Malay text in all the expected places, no English left where a visitor can read it (checked against a list such as "Write", "Next", "character", "step", "Shakespeare") and no script string the same as the English one. A Malay character model gets character wording and no Shakespeare bigram figure. The prompt is escaped in the textarea and the sheet title: this test caught a real bug, where the sheet title put the prompt into the HTML unescaped. The chips escape quotes and newlines and are plain ASCII, and the training row is translated ("CPU 2 teras"). The sample trimming works for plays and prose. An end-to-end export of a tiny Malay BPE checkpoint writes a Malay page. And the published `docs/malay.html` carries today's engine, tokenizers and page script. All 255 tests pass (4 skipped), up from 249 collected.

**Next.** Everything left on the roadmap needs a GPU (the `full` config on Colab). On the CPU side, the Malay BPE model overfits much more than the Shakespeare one (0.76 nats per token between train and validation), so dropout or a cosine schedule on the Malay text would be worth measuring.

## 2026-12-03: Training on Malay text

**Why.** "Train on a different dataset, such as Malay text" was the last roadmap item that fits on a CPU. `train.py --data` already took any UTF-8 file, so the real work was getting a Malay text with a clear licence that this machine can download, and cleaning it into something a 0.8M-parameter model can learn from.

**Where the text comes from.** New `prepare_malay.py` reads Malay Wikipedia (the Hugging Face copy of the 1 November 2023 dump, 368,628 articles) through the datasets-server rows API, using only `urllib`, so there's no new dependency. Wikipedia is CC BY-SA, so the script builds `data/malay.txt` locally and the text itself stays out of git, like Tiny Shakespeare. The raw articles weren't usable as they were. Most of Malay Wikipedia is one-line bot stubs ("Embung merupakan sebuah kampung yang terletak di Nepal."), every article ends with references, "see also" lists and categories, and stripped templates leave things like "Air (, formula kimia: H2O)". So `clean_article` normalises Unicode, turns dashes and curly quotes into ASCII, stops at the first "Rujukan", "Lihat juga", "Pautan luar" (or similar) heading, removes the empty brackets, and keeps only paragraphs that are at least 80 characters long, end in `.`, `!` or `?` and are pure printable ASCII. That last rule drops paragraphs with Jawi, Thai or accented names, and keeps the vocabulary at 95 characters instead of the 1,873 the raw text has. Articles with under 500 characters of prose left are dropped as stubs. To avoid getting only the oldest articles, it reads 64 pages of 100 spread evenly through the dump and interleaves them (first article of every page, then the second, and so on) until the next one would pass 1,115,394 characters, the length of Tiny Shakespeare. That also means the validation split, the last 10%, is a mix from across the dump. It takes about 17 s. Of 6,400 articles read, 1,465 survive and 401 are used: 1,095,947 characters.

**Numbers.** I trained the `small` config with each tokenizer, 5,000 steps with a constant learning rate and seed 1337, the same recipe as the Shakespeare BPE comparison, both side by side on the 2-core CPU with one thread each (16.3 and 17.2 minutes). On the full validation split (109,595 characters):

| | Characters | BPE, 512 tokens |
|---|---|---|
| Vocab / parameters | 95 / 824,415 | 512 / 931,584 |
| Characters per token (val) | 1.00 | 2.15 |
| Loss per token | 1.5525 | 3.1715 |
| Bits per character | 2.240 | 2.124 |
| Val - train loss at step 5000 (nats/token) | 0.15 | 0.76 |

BPE comes out 5.2% better per character, close to the 6.4% on Shakespeare. The same 256 merges stretch further on Malay (2.15 characters per token against 1.88), and looking at them shows why: the regular affixes became tokens (` ber`, ` ter`, ` peng`, ` meng`, ` mem`, `kan`, `nya`), along with common words like ` merupakan` and ` daripada`. The BPE model overfits a lot more here than on Shakespeare (0.76 nats per token between train and validation, against 0.47), which makes sense: each validation article brings names, places and dates the training articles never had. Its last step scored 2.126, a little worse than the picked step 4,500 at 2.124. It's the first time I've seen the last step lose, though by far less than the seed noise. I wouldn't compare 2.240 with Shakespeare's 2.327 to say which language is easier, because the texts also differ in vocabulary size and in being encyclopedia prose rather than verse. The BPE sample is mostly real Malay words; the character model makes up more of its own, and neither makes sense. Everything is in `results/malay_eval.txt` and the two training logs.

**Tests.** New `tests/test_prepare_malay.py` (26 tests, no network: the fetch is replaced). Cleaning keeps only the prose of an article shaped like a real one (lead paragraph with a stripped template, heading, short line, list item, a Jawi paragraph, then references); every end section stops it, even with stray spaces, but the same word inside a sentence doesn't; dashes, curly quotes, minus signs and no-break spaces become ASCII; empty and comma-led brackets are tidied; one non-ASCII character drops a paragraph; the output is printable ASCII and cleaning it again changes nothing. Page offsets are evenly spaced, never overlap and never run off the end. The corpus builder interleaves pages, skips empty ones, stops at an article boundary and never goes past the target. The fetcher asks for the right rows and retries once on a dropped connection, then gives up. And `main` with a fake dump writes the expected text, which `load_dataset`, `split_text` and the character tokenizer read back, and refuses to write a text much shorter than asked. All 249 tests pass, up from 223.

**Next.** Put the Malay BPE model in the browser demo. `export_web.py` already handles BPE checkpoints, but the page's wording is all about Shakespeare, so it needs the dataset's name and description to come from the checkpoint or a flag.

## 2026-12-01: A top-p slider in the browser demo and the Gradio app

**Why.** Yesterday top-p went into `generate()` and `sample.py`, but most people only ever meet this model through the demo page, and there it still only had temperature. The demo's whole point is showing the probabilities, and top-p is easiest to understand by watching it: drag a slider and see which guesses get thrown away at this step.

**What changed.** `web/engine.js` has a new `nucleusMask(p, topP)`, the same rule as `top_p_filter`: rank the probabilities, keep a token while the ones ranked above it hold less than `topP`, so the top token is always kept and so is the one that crosses the line. Ties go to the lowest id. `session.pick()`, `session.probs()` and `generator()` take `topP` as an extra, optional argument, applied after temperature and top-k like `GPT._sample`. When it's 1 the filter isn't run at all and `rand()` is still called once per token, so a seeded sample comes out the same as before. The page has a top-p slider from 0.5 to 1.0 under temperature, starting at 1.0 ("off"). With it on, the guesses panel shows the odds the page really draws from: guesses outside the nucleus say `cut` and fade out, and the rest are renormalised. The sheet title and panel text name the setting. The Gradio app gets the same slider, and 1.0 passes `top_p=None` to `generate()`.

**Checking it.** The new `docs/index.html` has the same weights and the same sample on load as before. I ran the old engine (from git) and the new one side by side in Node on the committed model with a seeded random generator: 2,000 tokens at three settings (temperature 0.8, 1.0, and 1.2 with top-k 10) came out identical, and identical again with `topP: 1`. In headless Chromium, after `ROMEO:\nWhat say` at top-p 0.8 the panel kept a space (46%), `s` (27%) and `,` (27%) and marked the other five guesses as cut, and a 600-character write at temperature 0.8 and top-p 0.9 ran with no page errors. I also rebuilt `docs/bpe.html`, which meant retraining the BPE checkpoint (it isn't in git). It reproduced the same losses at every eval and the same 2.177 bits per character, and the page has the same sample and the same weights. Its config now also records `tie_weights: false` and it picks up the engine's weight-tying support, which it was missing. The retrain took 25.2 minutes this time because the test suite was running alongside it, so I kept the page's training row at the original 14 minutes.

**Tests.** New `tests/test_web_top_p.py` (9 tests, with a Node helper `tests/run_sampler.js` that uses a seeded generator so Python can replay each draw). It checks the mask on hand-picked probabilities, including ties, unnormalised scores and a tiny top-p. On 360 random cases, the engine keeps exactly the tokens `top_p_filter` keeps. Bad values are refused. On the committed model, seeded runs at four settings only ever pick tokens inside the nucleus, each pick is the inverse-CDF pick of its draw, and the shown odds are the cut and renormalised plain ones. With top-p left out or set to 1, the draws are identical and plain. The page starts with top-p off and passes it on every draw, the published page carries the current engine, and the app's slider reaches `generate()`. Loosening the cut-off (`>` for `>=`) or dropping the filter from `pick()` makes tests fail. All 223 tests pass, up from 214.

**Next.** The only roadmap item left that fits on this machine is training on a different dataset. `train.py --data` already takes any UTF-8 file, so the work there is finding a Malay corpus with a clear licence that I can download here, then training and scoring it with BPE, since its characters won't be Shakespeare's 65.

## 2026-11-30: Nucleus (top-p) sampling

**Why.** All the recent work has been about the model's probabilities, but the text people actually read also depends on how those probabilities get sampled, and `generate()` only had temperature and top-k. Top-k cuts the same number of tokens at every step, which is the wrong shape for a character model: halfway through "ROMEO" the next character is almost certain, while at the start of a line twenty different ones are plausible. Top-p cuts by probability mass instead, so the number of tokens kept follows the model's confidence.

**What changed.** New `top_p_filter` in `model.py` takes logits (B, V), sorts each row, and keeps a token if the tokens ranked above it hold less than `top_p` of the probability. Everything else becomes -inf, put back in vocabulary order with a scatter, so a softmax renormalises over what's left. The most likely token is always kept (nothing is ranked above it), and so is the token that takes the total past `top_p`. `_sample` applies it after temperature and top-k, and `generate()` and `sample.py` take `top_p` / `--top-p`. `top_p=1.0` skips the filter, so the samples are exactly the same as without it, and anything outside (0, 1] is refused with a clear error. Nothing else changes: the default is off, so `checkpoints/ckpt.pt`, the browser demo and the app sample the same way as before.

**Numbers.** On the committed model, over the full validation split, top-p 0.9 keeps 6.3 of the 65 characters on average (median 4, max 32), and only one character for 19.6% of predictions. At 0.8 it's 4.5 on average and one character 28.7% of the time. Then I generated 8 rows of 5,000 characters per setting (seed 1337, with the KV cache, about 10 s each) and counted how many generated words exist in the training text, how many are distinct, and the model's own bits per character on what it wrote:

| Setting | Real words | Distinct | Bits/char |
|---|---|---|---|
| Temperature 1.0 | 84.8% | 28.4% | 2.108 |
| Top-k 10 | 89.4% | 21.9% | 1.919 |
| Top-p 0.95 | 90.0% | 22.7% | 1.909 |
| Temperature 0.8 | 91.5% | 20.3% | 1.827 |
| Top-p 0.9 | 92.4% | 19.2% | 1.820 |
| Top-p 0.8 | 95.2% | 14.2% | 1.687 |
| Temperature 0.8 + top-p 0.9 | 95.7% | 13.7% | 1.652 |

I expected top-p to clearly beat temperature, and it doesn't. Every way of cutting the tail moves along the same line: more real words, fewer distinct ones. Top-p 0.95 is slightly ahead of top-k 10 on both, but top-p 0.9 and temperature 0.8 end up in about the same place. So it's a nicer knob to turn, not free quality. One seed and one prompt, so I wouldn't read anything into differences of a point or so. Output is in `results/top_p.txt`.

**Tests.** New `tests/test_top_p.py` (15 tests): on hand-picked probabilities it keeps exactly the fewest tokens that reach `top_p`; the top token survives even a tiny `top_p`; kept logits are untouched, rows are filtered independently, and dropping the least likely kept token always falls below `top_p`; shuffling the vocabulary shuffles the result the same way; the input isn't modified; bad values are refused by the filter, `generate()` and `sample.py`; 20,000 draws never hit a dropped token and match the renormalised probabilities; it combines with temperature and top-k in the right order; `top_p=1.0` gives exactly the same samples as no top-p; replaying a generated sample step by step, every token was inside that step's nucleus; the cached and uncached paths agree inside the window; and `sample.py --top-p` runs and is reproducible with a seed. Skipping the scatter back to vocabulary order, or loosening the cut-off, makes four of them fail. All 214 tests pass, up from 199.

**Next.** Add top-p to `web/engine.js` and give the browser demo and the Gradio app a top-p control, keeping the default sample on load the same.

## 2026-11-29: A 32-character window, compared at equal context

**Why.** The last two entries showed the character model gets nothing measurable from characters more than about 16-32 back. If that's right, a model trained with a 32-character window should do as well as the 64-character one, so I trained one and checked. The catch is the comparison itself: `evaluate.py` always scored a checkpoint with its own `block_size`, so two models with different windows were scored with different amounts of context, and there was no way to give them the same.

**What changed.** `evaluate.py` has a new `--window N` and a `window` argument on every scoring function (`total_nll`, `evaluate_text`, `per_target_nll`, `nll_by_context`, `loss_by_context`, `loss_by_char_context`). It caps the window the model reads at N tokens instead of `block_size`, and `--stride` then counts against N, so `--window 32 --stride 1` predicts every target from exactly the 32 tokens before it, whatever the checkpoint was trained with. `check_window` refuses a window bigger than the checkpoint's `block_size` (its position table only has that many rows), and the command line now turns a bad `--window` or `--stride` into a one-line error with the checkpoint's name instead of a traceback. The default is unchanged, and every existing number comes out the same. No training code changed: `--block-size` and `--batch-size` already override the preset.

**Numbers.** I trained the `small` config for 5,000 steps with the default window (64, batch 32) and with `--block-size 32 --batch-size 64`, which keeps 2,048 characters per step, on seeds 1337 and 1. Each pair ran side by side with one CPU thread each. The 64-window runs reproduced the earlier ones exactly (2.319 and 2.305 bits per character for the last step). In bits per character on the full validation split:

| Scored with | Seed | 64 window | 32 window |
|---|---|---|---|
| Back-to-back windows (default) | 1337 / 1 | 2.319 / 2.305 | 2.350 / 2.359 |
| `--stride 1` (full window every time) | 1337 / 1 | 2.278 / 2.273 | 2.252 / 2.267 |
| `--window 32 --stride 1` | 1337 / 1 | 2.270 / 2.258 | 2.252 / 2.267 |

By the default score the 32 window looks 0.03-0.05 bits worse, but half its targets get 16 characters of context or fewer under that scoring, against a quarter for the 64 window, and `--by-context chars` shows it level or ahead at every context length except 9-16 on seed 1. With a full window for every prediction, which is what generation sees, it averages 2.260 against 2.276. A 0.016 gap from two seeds is inside the noise I measured with `seeds.py`, so I'd call it the same. The surprise is the last row: the 64-window model scores better when it only gets the last 32 characters than with its whole window, on both seeds (by 0.008 and 0.015). So the far half of the window isn't just unused, it slightly hurts. The 32-window runs were a bit quicker, 14.3 against 16.2 minutes for seed 1337 and 17.7 against 19.1 for seed 1 (that pair shared the CPU with the test suite for its first 8 minutes). Scoring two checkpoints with `--stride 1` took 134-135 s, and 82-84 s with `--window 32`. Everything is in `results/window_eval.txt`.

I kept 64 as the default, so `checkpoints/ckpt.pt`, the demo and the Gradio app don't change.

**Tests.** In `tests/test_evaluate.py`: no window and `window=block_size` give identical scores; a window that is too big or too small, or a stride longer than the window, is refused; for windows of 1, 3 and 5 with back-to-back windows and with `--stride 1`, every target gets the context it should and the score of a reference that runs one forward pass per target; a block-size-8 model read through a 4-token window scores exactly like the same weights with a 4-row position table, for three strides; the context tables stop at the window; and the command line prints the windowed score and gives a clean error for a bad window or stride. 199 tests pass, up from 188.

**Next.** Two seeds can't separate 2.260 from 2.276. Training a 16-character window would show where the cost really starts, and it is another cheap CPU run.

## 2026-11-28: Loss by context length, counted in characters

**Why.** Yesterday's breakdown showed the character model stops improving after about 16-32 characters of its 64. The obvious follow-up was the BPE model, whose 64-token window holds about 120 characters: does it use the extra text? `--by-context` couldn't answer that, because it counts context in tokens, and a token is one character or several. "16 tokens of context" is about 30 characters for BPE and 16 for the character model, so the two tables don't line up.

**What changed.** `evaluate.py` has a new `per_target_nll`, which runs the same windows as before but keeps each target's -log p and how many tokens it could see, instead of adding them into slots straight away. `nll_by_context` is now just those scores added up by context length (the existing tests still pass on it unchanged). `token_char_counts` gives the number of characters each token adds to the text: 1 for the character tokenizer, and for byte-level BPE the number of characters that *start* inside the token, so a token holding only the tail of a multi-byte character counts for none and the counts add up to `len(text)` exactly. `loss_by_char_context` turns each target's token context into characters with a running total of those counts, buckets the targets by characters (power-of-two buckets, rounded up so they line up between models), and reports each bucket's bits per character: its nats over the characters its target tokens spell out. `python evaluate.py ckpt.pt bpe/ckpt.pt --by-context chars` prints a table per checkpoint and then the buckets side by side. Plain `--by-context` still counts tokens, as before.

**Numbers.** I didn't have the BPE checkpoint on this machine, so I retrained it with the same command as on 2026-11-15 (`small` config, 5,000 steps, 2-core CPU, 17.3 minutes with the test suite running alongside for part of it). It printed the same losses at every eval as `results/train_log_bpe.txt` and the same full-split score, 2.177 bits per character. Scoring both checkpoints with `--by-context chars` took 6.3 seconds. In bits per character:

| Context (chars) | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | 65-128 | 129-256 |
|---|---|---|---|---|---|---|---|---|---|
| Characters | 3.662 | 3.025 | 2.602 | 2.393 | 2.331 | 2.265 | 2.267 | | |
| BPE | 3.152 | 2.954 | 2.504 | 2.257 | 2.202 | 2.166 | 2.146 | 2.150 | 2.170 |

For the character model the table is exactly yesterday's, as it should be. The BPE model keeps improving slightly longer (0.02 bits from 17-32 to 33-64 characters), but the 65-128 bucket, which holds 45% of its targets and is text the character model never sees, is no better than 33-64. So BPE's 6.4% lead doesn't come from seeing further back. It is 0.10-0.14 bits per character better at every length from 5 characters on, which points at the tokens themselves: predicting a common word piece in one go is easier than spelling it out. It isn't a perfectly controlled comparison, since a BPE target is a whole token and its buckets hold different predictions from the character model's. Counted in tokens, the BPE model is best at 9-16 tokens (4.005 bits per token) and a little worse at 33-64 (4.075), so the far end of its window may even hurt slightly. The output is in `results/context_eval_chars.txt`.

**Tests.** In `tests/test_evaluate.py`: `per_target_nll` adds up to `total_nll` and gives every target the score and context of a reference that runs one forward pass per target, for back-to-back windows and `--stride 1`; `nll_by_context` is the per-target scores summed by context; `token_char_counts` adds up to the text on accents, CJK and emoji, with every prefix credited with the characters started so far; for the character tokenizer the character buckets equal the token buckets; for a tiny BPE model every bucket matches decoding each target's context by hand, for three strides, and the rows add back up to `evaluate_text`'s bits per character; and the command line prints both tables and the side-by-side one, while plain `--by-context` still counts tokens. Swapping the character count for the token count makes four of them fail. All 188 tests pass.

**Next.** The far end of the window doesn't help either model. A cheap thing to try is training with `block_size` 32 and the same number of steps, which should be faster and, if this is right, score about the same.

## 2026-11-27: Loss by context length

**Why.** The model has a 64-character context window, but I had no number for how much of it the model actually uses. The README says it loses track of speakers after about a line, and the key/value cache restarts from the newest half of the window without any measurable cost, which both hint that the far end of the window isn't doing much. I wanted to measure that instead of guessing, and it doesn't need any training, so it fits on this CPU.

**What changed.** `evaluate.py` has a new `nll_by_context`, which runs exactly the same windows as `total_nll` but adds each target's -log p to a slot for how much context it had: in a window that starts at `begin`, the target at position p is predicted from `ids[begin : begin+p+1]`, so it saw p+1 tokens. `loss_by_context` groups those slots into power-of-two buckets (1, 2, 3-4, 5-8, ... up to the context window) and `python evaluate.py --by-context` prints one table per checkpoint. I pulled the window layout out of `total_nll` into `score_windows` so both functions use the same one, and left `total_nll`'s own sum alone so every number it gave before is unchanged.

**Numbers.** For the committed `checkpoints/ckpt.pt` on the full validation split (4.4 s for both tables on the 2-core CPU), in bits per character:

| Context (chars) | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 |
|---|---|---|---|---|---|---|---|
| Bits/char | 3.662 | 3.025 | 2.602 | 2.393 | 2.331 | 2.265 | 2.267 |

Going from 1 to 3-4 characters of context saves a whole bit, and 9-16 is nearly there. After that it is flat: 17-32 and 33-64 score the same, and in 8-character bins the second half of the window goes 2.286, 2.304, 2.240, 2.239, which is noise around the same level rather than a trend. So the model gets nothing measurable from characters more than about 16-32 back. That also explains the gap between the default score (2.327) and `--stride 16` (2.272): with back-to-back windows a quarter of the targets have 16 characters of context or fewer, while with stride 16 every target sees at least 48. The output is in `results/context_eval.txt`. I don't have the BPE checkpoint on this machine, so I haven't run it there yet.

**Tests.** In `tests/test_evaluate.py`: the slots add up to `total_nll` and count every target once for several lengths and strides; with back-to-back windows and with `--stride 1`, every slot matches a reference that scores each target in its own forward pass with exactly the context it should have; the buckets cover every length from 1 to the window exactly once; the bucket rows average back to `evaluate_text`'s loss and leave out empty buckets; the model's train/eval mode is left alone; and on the committed checkpoint the first buckets fall steadily and the command line prints the same table. I checked that putting the losses in the wrong slots makes six of them fail. All 164 tests pass.

**Next.** Run `--by-context` on the BPE model, which sees about 120 characters per window, to check whether it uses the extra text or flattens out just as early.

## 2026-11-26: Resume an interrupted training run exactly

**Why.** The one open roadmap item I can't finish on this machine is training the `full` config on a GPU, and the plan for that is a free Colab T4. Free Colab sessions disconnect, and until now a disconnect meant starting again from step 0, with the checkpoints gone along with the VM. So before spending GPU time, training has to survive being cut off.

**What changed.** At every evaluation except the last, `train.py` now writes `resume.pt` next to the checkpoints: the weights, the AdamW state (its running averages and step counts), the state of the random number generators, the step it got to, the best validation loss so far and the history. Running the same command with `--resume` loads all of that, skips the evaluation it already did at that step, and carries on. The random state is saved right after the eval and the `ckpt.pt` save, which is exactly where the next training step starts drawing its batch and dropout masks, and it is restored last, after building the model, so nothing in between moves it. The tokenizer comes back from the saved state too, so a BPE run doesn't learn its merges again.

`--resume` refuses to mix two runs: it compares the model and training settings, the seed and a SHA-256 of the training text with the ones the run started with, and prints each one that differs. With no `resume.pt` it just starts from step 0, so the Colab notebook can use the same command for the first session and every one after it. `--stop-at N` stops at the first evaluation at or after step N, which is how the tests cut a run off, and is handy for splitting a long run across sessions. `resume.pt` is written to a temporary file and renamed, so a cut-off in the middle of saving leaves the previous one, and it is deleted once the last step is trained.

`seeds.py` had a related bug: it skipped any seed with a `ckpt.pt`, but `train.py` writes `ckpt.pt` at step 0, so a seed cut off half way was treated as finished and scored half-trained. Now a seed is finished when it has `final.pt`, a seed with `resume.pt` is continued (its log is appended to), and a lone `ckpt.pt` is still treated as an older finished run. The Colab notebook now mounts Google Drive, trains into it with `--resume`, and samples from the checkpoint there, instead of writing over `checkpoints/ckpt.pt`.

**Numbers.** I trained the `small` config for 2,000 steps on Tiny Shakespeare twice, side by side with one CPU thread each: once in one go, and once stopped at step 1,000 and then resumed. The resumed run printed the same losses at every eval, and the two ended with bit-for-bit identical `ckpt.pt` and `final.pt` weights, history, full-split score (2.497 bits per character at step 2,000) and sample. The logs are in `results/resume_check.txt`. `resume.pt` is 9.9 MB for the `small` model, three times a checkpoint because AdamW keeps two running averages per weight, and works out to about 130 MB for `full`. I haven't run this on a GPU, where some kernels aren't bit-for-bit deterministic, so there I only expect the same run, not the same bits.

**Tests.** New `tests/test_resume.py`: a run stopped at step 6 of 12 and resumed matches an uninterrupted one exactly (weights of both checkpoints, history, `val_full`, the eval lines and the sample) for the default recipe, for warmup + cosine with clipping, and for BPE with tied weights; `resume.pt` holds AdamW's three steps and no `.tmp` file is left behind; a different learning rate, seed, step count or text is refused with the setting named, while the same text in another file is accepted; `--resume` with nothing to resume trains exactly like a plain run; and `seeds.py` continues a seed that was cut off, appends to its log, ends with the same weights as a seed trained in one go, and then skips it. I checked the main test fails if either the random state or the optimizer state isn't restored. All 133 tests pass.

**Next.** Run the `full` config on a Colab T4 with the notebook and add the result to the table.

## 2026-11-25: An exact validation score at the end of every training run

**Why.** Yesterday `train.py` started keeping the last step (`final.pt`) as well as the step with the best estimated validation loss (`ckpt.pt`). But the training log still ended with the 50-batch estimate, and finding out which of the two was really better meant a separate `evaluate.py` run (or a `seeds.py --pick both` sweep). The number I actually compare runs with should be in the log of every run.

**What changed.** When training ends, `train.py` now scores `final.pt` and `ckpt.pt` on the whole validation split with `evaluate_text`, the same function `evaluate.py` uses, so every token is scored exactly once with back-to-back 64-character windows. It prints one line with both scores and the difference, and saves the score in each checkpoint as `val_full` (loss per token, bits per character, the number of characters and the stride). The last step is scored from the model already in memory; the picked step is loaded back from `ckpt.pt` only if it is a different step, into a copy of the model. My first version built a fresh `GPT` for it instead, and a test caught that this changed the sample written after training: building a model draws its random starting weights, which moves the random state on. `--no-full-eval` skips the whole thing, for a validation text too large to score quickly.

`seeds.py` now scores the last step by default (`--pick final`), which is what yesterday's results pointed to. A run from before `final.pt` existed only has `ckpt.pt`, so the default scores that one and prints a note; `--pick both` still refuses it, because there is nothing to compare it with.

**Numbers.** I reran seed 1 of both schedules (`small` config, 5,000 steps, two at a time with one thread each on the 2-core CPU, 18.5-18.6 minutes each). Both runs reproduced yesterday's logs exactly, and they now end with:

| Run | Picked step | Bits/char, picked | Bits/char, last step | Last - picked |
|---|---|---|---|---|
| Constant, seed 1 | 4500 | 2.318 | 2.305 | -0.013 |
| Warmup + cosine, seed 1 | 4500 | 2.283 | 2.273 | -0.010 |

`evaluate.py` gives the same four numbers for the four files. Scoring one checkpoint of the small model takes 2.7 seconds on one core (1.6 seconds on two), so the two together add under half a percent to an 18-minute run. The logs are in `results/full_eval.txt`.

**Tests.** In `tests/test_train.py`, a tiny run at two learning rates (one where the last step is the best and one where it isn't) checks that the `val_full` saved in each checkpoint is exactly what `evaluate_text` gives for that file, that the printed line matches, that it says "the same step" only when it is, and that a run with `--no-full-eval` saves no score and writes exactly the same sample. In `tests/test_seeds.py`, the default now scores `final.pt`, falls back to `ckpt.pt` with a note for the committed checkpoint, and `--pick both` refuses a run with no `final.pt`. All 124 tests pass.

**Next.** The roadmap's other open item that fits a CPU is training on a different text, such as Malay. That needs a Malay corpus with a clear licence, which I haven't picked yet.

## 2026-11-24: Keeping the last step as well as the best-estimated one

**Why.** Yesterday's sweep showed that `train.py` sometimes saves step 4,500 instead of step 5,000. It keeps whichever step had the lowest *estimated* validation loss, and that estimate is only 50 random batches, too noisy to tell apart two evals a few thousandths of a nat apart. With the cosine schedule the last 500 steps run at the lowest learning rate, so throwing them away on a noisy estimate seemed wrong, and it adds noise to every comparison in the README.

**What changed.** `train.py` now writes `final.pt`, the weights after the last step, next to `ckpt.pt`. Both checkpoints are built by one `save_checkpoint` helper, so they carry the same config, tokenizer and run details, and `final.pt` loads anywhere `ckpt.pt` does. `ckpt.pt` is chosen exactly as before; I checked that a short run with the old and new `train.py` gives identical `ckpt.pt` weights and the same sample. The summary line now says which step was best. `seeds.py` has a new `--pick best|final|both`: `final` scores the last steps, and `both` scores the two checkpoints of every run and prints a table of the difference per run, with its mean, spread and how often each side wins. Old checkpoints have no `final.pt`, so they only work with `--pick best` and anything else gives a clear error. `final.pt` and the new run folder are in `.gitignore`.

**The runs.** I retrained the four runs that had picked step 4,500: constant rate and warmup + cosine, seeds 1 and 1337, `small` config, 5,000 steps, two at a time on the 2-core CPU (16.5-17.7 minutes each). The seed-1 runs came out bit-for-bit the same as yesterday (2.318 and 2.283 bits per character for the picked step). Seed 1337 differs a little from the README's older numbers (2.332 against 2.341 for constant), because those were trained on an earlier PyTorch version. On the full validation split:

| Run | Picked step | Bits/char, picked | Bits/char, last step | Last - picked |
|---|---|---|---|---|
| Constant, seed 1 | 4500 | 2.318 | 2.305 | -0.013 |
| Constant, seed 1337 | 4500 | 2.332 | 2.319 | -0.014 |
| Cosine, seed 1 | 4500 | 2.283 | 2.273 | -0.010 |
| Cosine, seed 1337 | 4500 | 2.272 | 2.264 | -0.008 |

**What it says.** The last step won all four times, by 0.011 bits per character on average (std 0.003), which is about one seed-to-seed standard deviation. The estimate can be badly off: for cosine seed 1337 it said step 5,000 was 0.018 nats *worse* than step 4,500, and on the full split it is 0.008 bits better. With the constant rate I expected the pick to go either way, but in both runs the last step was still better. Seeds 2 and 3 already picked step 5,000, so with the last step for seeds 1-3 the constant rate averages 2.307 (std 0.008) and warmup + cosine 2.269 (std 0.005). The schedule gain becomes 0.038 bits (1.6%), close to the 0.039 the picked checkpoints give for the same three seeds, and the spread between seeds shrinks, so part of what I measured as seed noise yesterday was really checkpoint-picking noise. The logs and the full `seeds.py --pick both` output are in `results/pick_final.txt`.

**Tests.** In `tests/test_train.py`, a tiny run at two learning rates checks that `ckpt.pt` holds the step with the lowest estimate and `final.pt` the last step with its own estimate, that they are the same weights exactly when the last step was the best and different otherwise, and that both have the config, tokenizer and seed. In `tests/test_seeds.py`: `compare` pairs each run with its last step and gets the differences, spread and win counts right, and refuses lists of different lengths; `final_path` errors for checkpoints without a `final.pt`, including the committed one; and `seeds.py --pick both` trains two seeds and prints all three tables, and `--pick final` scores only `final.pt`. 121 tests pass.

**Next.** Make `--pick final` the default for `seeds.py`, or drop the 50-batch pick altogether for schedules that decay, and rerun the earlier comparisons on the last step. The committed `checkpoints/ckpt.pt` and the demo stay as they are for now.

## 2026-11-23: How much does the seed move the result?

**Why.** The last three entries compared single runs: warmup + cosine decay against a constant rate, tied against separate weights, BPE against characters. Each run is one draw. The seed sets the starting weights, the order of the random batches and the dropout masks, so I had no idea whether a 0.010 bits-per-character gap was a real effect or just a different draw. Yesterday's entry ended on exactly that question.

**What changed.** New `seeds.py` runs `train.py` once per seed (everything after `--` is passed through), saves each run into `<out>/seed<N>/` with its log, scores every checkpoint on the full validation split with `evaluate.py`, and prints each run plus the mean, sample standard deviation and range. A seed that already has a checkpoint is skipped, so a sweep that gets interrupted can be restarted with the same command, and `--ckpts` folds in runs trained earlier. It refuses `--seed`, `--out` and `--data` after the `--`, because it sets those itself. `train.py` now saves `seed` in the checkpoint so runs can be told apart; it doesn't change anything else, and `checkpoints/ckpt.pt` loads as before (its seed shows as `?`).

**The runs.** The character model, `small` config, 5,000 steps, seeds 1, 2 and 3, once with the constant rate and once with warmup + cosine decay. Six runs on the 2-core CPU, two at a time with one thread each, about 18.5 minutes per run. Bits per character on the full validation split:

| | Seed 1337 (earlier) | Seed 1 | Seed 2 | Seed 3 | Mean of 4 | Std of 4 | Std of the 3 new |
|---|---|---|---|---|---|---|---|
| Constant | 2.341 | 2.318 | 2.300 | 2.315 | 2.319 | 0.017 | 0.010 |
| Warmup + cosine | 2.273 | 2.283 | 2.264 | 2.270 | 2.273 | 0.008 | 0.010 |

**What it says.** One standard deviation is about 0.01 bits per character and the range over three seeds is 0.018, for both schedules. So:

- The schedule is a real gain, just smaller than I reported. The cosine run beats the constant one for every seed, and the means differ by 0.046 bits (2.0%), about five standard errors. The single-run comparison said 0.068 (2.9%), because seed 1337 turned out to be the worst constant run of the four.
- Weight tying (2.283 against 2.273) is inside the noise. Seed 1 without tying scored 2.283 too. So "tying doesn't help at this size" stands, but "it's slightly worse" isn't supported.
- The BPE gain over characters (2.177 against 2.327, single runs) is about 15 standard deviations, so it is safe even before running BPE seeds.

The seed-1337 runs came from earlier sessions, possibly on another PyTorch version, so I keep the three-seed numbers separate in the table.

**Something I noticed.** Seed 1 picked its checkpoint at step 4,500 in both schedules, because `train.py` keeps the step with the best *estimated* validation loss, and that estimate is only 50 random batches. With the cosine schedule the learning rate is at its lowest at the end, so step 5,000 should be the better model, and the 50-batch estimate can't tell 0.005 apart reliably. That adds a little noise to every result in the README.

**Tests.** New `tests/test_seeds.py`: `spread` matches Python's `statistics` module, with no standard deviation for one run; the report lists every run (old checkpoints with `?` for the seed); two `train.py` runs with the same seed give exactly the same weights and a different seed doesn't, which is what makes seed comparisons mean anything; `seeds.py` trains two seeds, writes their logs, prints the summary and skips them on a second run; it refuses the arguments it sets itself; and `--ckpts` on the committed checkpoint reproduces the README's 2.327. 116 tests pass.

**Next.** Score the final checkpoint as well as the best-estimated one (or estimate the validation loss with more batches), so checkpoint picking stops adding noise to the comparisons.

## 2026-11-22: Weight tying between the embedding and the output layer

**What changed.** The token embedding (`token_embedding_table.weight`) and the output layer (`lm_head.weight`) are both `(vocab_size, C)` matrices: one turns token i into a vector, the other scores a vector against row i to predict token i. New `tie_weights` in `GPTConfig`, set with `train.py --tie-weights`, makes them the same tensor, the way GPT-2 does it. The output bias stays separate. Because the two uses share one tensor, backprop adds both gradients into it, so every row gets updated on every step through the output layer, not only the rows of tokens that appeared in the input. It saves `vocab_size * C` parameters: 8,320 for the character model (816,705 -> 808,385) and 65,536 for the 512-token BPE model (931,584 -> 866,048). `num_params()` already counted a shared tensor once, and AdamW gets it once too.

**Everything else that loads a model.** The flag lives in the model config, so `sample.py`, `evaluate.py`, `app.py` and `export_web.py` rebuild a tied model from its checkpoint with no extra code, and `torch.save` stores the shared matrix once. The exporter leaves `lm_head.weight` out of the page for a tied model, and `web/engine.js` uses the embedding matrix when the output weight is missing, which made the page for the tied character model about 22 KB smaller (2.20 MB). It is off by default and old checkpoints have no `tie_weights` key, so `checkpoints/ckpt.pt` loads untied as before. The rebuilt `docs/index.html` changes in two places only, the new engine lines and `"tie_weights": false` in its config; the weights and the sample shown on load are identical.

**Does it help? Not here.** I trained both tokenizers with tying and compared them against the untied runs already in the README, with the same seed and settings (characters with warmup + cosine decay, BPE with a constant rate), 5,000 steps on the 2-core CPU, then ran `evaluate.py` over the full validation split:

| | Characters, separate | Characters, tied | BPE, separate | BPE, tied |
|---|---|---|---|---|
| Parameters | 816,705 | 808,385 | 931,584 | 866,048 |
| Best estimated val loss | 1.5650 | 1.5711 | 2.8381 | 2.8476 |
| Train loss at step 5000 | 1.3630 | 1.3705 | 2.3695 | 2.3886 |
| Bits per character, full split | 2.273 | 2.283 | 2.177 | 2.184 |

Both tied models are slightly worse, by 0.010 and 0.007 bits per character. The train loss is higher as well, so the tie isn't acting as a regulariser that closes the train/val gap; it just takes away a little capacity. That fits the usual explanation for why tying helps big models: with a 50k vocabulary the embedding is a large share of the parameters and most rows are rarely seen as inputs, so the extra gradient through the output layer matters. With 65 characters, every row is seen constantly and the matrix is 1% of the model. Even at 512 BPE tokens (7% of the model) it didn't pay off at 5,000 steps. Early in training the tied runs were clearly behind (val 2.052 against 1.985 at step 500 for characters) and then mostly caught up. These are single runs and I don't know the seed-to-seed spread yet, so the gaps could be noise, but there is no sign of a gain. The defaults stay untied. The logs are in `results/train_log_tied.txt` and `results/train_log_bpe_tied.txt`.

**Tests.** New `tests/test_weight_tying.py`: a tied model holds one tensor for both layers (with its own bias); parameter counts drop by exactly `vocab_size * C` for both vocabularies; a tied model gives exactly the same logits as an untied one with a copied matrix; the shared gradient is the sum of the embedding and output-layer gradients, and tokens missing from the input still get one; an AdamW step keeps the tie; a saved tied model loads back tied with identical outputs; the committed checkpoint stays untied; the export ships the matrix once; the JavaScript engine matches PyTorch on tied character and BPE models without `lm_head.weight`; and `train.py --tie-weights` runs end to end and saves a tied checkpoint. 109 tests pass.

**Next.** Measure the seed-to-seed spread of the `small` config (a few runs with different `--seed`), so differences like these, and the earlier schedule and BPE results, can be judged against it.

## 2026-11-21: Learning-rate warmup, cosine decay and gradient clipping

**What changed.** `train.py` has always used the same learning rate for every step. New `get_lr()` gives the rate for each step, and `--lr-schedule cosine` turns on a linear warmup over `--warmup-iters` steps (100 by default, starting at 1/100 of the peak rather than 0) followed by half a cosine down to `--min-lr` (a tenth of the peak by default) at the last step. `--grad-clip N` calls `clip_grad_norm_` before each AdamW step, which scales every gradient by the same factor so their combined norm is at most N. Both are off by default, and I checked the default path is unchanged: 500 steps of the `small` config give exactly the same losses before and after the change (val 1.9976 at step 500). The progress lines now also show the average gradient norm since the last eval, plus the learning rate when a schedule is on, and the checkpoint records the settings it was trained with.

**Measuring it.** The committed checkpoint isn't a fair baseline any more: batching the attention heads changed the random starting weights, so I retrained with a constant rate first. Three runs of the `small` config, 5,000 steps, eval every 500, same seed, one after another on the 2-core CPU, then `evaluate.py` over the full validation split:

| | Constant 1e-3 | Warmup + cosine | Warmup + cosine, clip 1.0 |
|---|---|---|---|
| Best estimated val loss (step 4500) | 1.6101 | 1.5650 | 1.5635 |
| Loss per character, full split | 1.6225 | 1.5756 | 1.5755 |
| Bits per character | 2.341 | 2.273 | 2.273 |
| Time | 12.0 min | 11.7 min | 11.7 min |

So the schedule is worth 2.9% fewer bits per character at no extra cost. For comparison, that is a bit under half of what switching to BPE gained (6.4%). The cosine run is already a little ahead at step 500 (estimated val loss 1.985 against 1.998), and the gap widens as the rate falls, to 0.045 nats at step 4500. The train loss drops faster too, so the train/val gap at step 5000 is 0.22 nats against 0.21, about the same.

Clipping did nothing measurable. The average gradient norm per 500 steps stayed between 0.96 and 1.14 in that run, so a limit of 1.0 only trims ordinary steps a little, and the estimated val losses stay within 0.013 of the unclipped run at every eval and end up the same on the full split. It is still there as an option for bigger configs or higher learning rates, where it is more likely to matter, but I have no measurement of that yet.

**Tests.** New `tests/test_train.py`: the constant schedule returns the same rate for all 5,000 steps; warmup starts at `lr / warmup_iters` and climbs in equal steps to the peak; the decay has no jump where warmup ends, never goes up, is halfway between peak and floor at its midpoint, matches the formula at an arbitrary step and ends exactly at `min_lr`; the default floor is a tenth of the peak, steps past the end stay at the floor, and an unknown schedule is an error; and a tiny `train.py` run with `--lr-schedule cosine --warmup-iters 2 --grad-clip 0.5` finishes, prints the rate and gradient norm, and saves the settings in its checkpoint. 98 tests pass.

**Next.** Retrain the committed small model with the cosine schedule and rebuild `docs/index.html` from it. That will change the demo's sample and spec table, so it is its own change.

## 2026-11-20: A key/value cache for generate()

**What changed.** `generate()` used to run the whole context window through the model for every new token, even though only the last token is new. A token's key and value never change once computed, because it only attends to itself and the tokens before it, so they can be kept. New `KVCache` in `model.py` stores every layer's keys and values, shape `(B, nh, t, H)`, and `forward()` takes an optional `cache`: the new tokens get positions after the cached ones, their keys and values are appended, and the causal mask uses rows `P..P+T-1` so they can see the cached positions. `generate(use_cache=True)` then feeds one token per step through `next_logits()`. `sample.py --kv-cache` turns it on. It is off by default, so `train.py`, `export_web.py` and `app.py` sample exactly as before, and the rebuilt `docs/index.html` is byte for byte the same.

**When the window fills.** The position embeddings are absolute, so the cache can't slide: dropping the oldest token would move every other token to a new position and change all their keys. Rerunning the full window each step would bring back the cost the cache is meant to remove. So when the cache is full, `next_logits()` rebuilds it from the newest half of the window, the same rule `web/engine.js` already used. The model then sees between 32 and 64 tokens instead of always 64, and samples past the first window are different from the uncached ones. I checked what that costs with `evaluate.py`: the half-window rule is the same as windows that start every 33 tokens, and `--stride 33` gives 2.272 bits per character on the validation split, against 2.281 for `--stride 1` (always a full 64-token window). So the shorter context doesn't hurt this model at all, and is even slightly better.

**Speed (2-core CPU, 1,000 tokens from a newline, best of 3).**

| | No cache | Cache | Speedup |
|---|---|---|---|
| `small` (committed checkpoint, 64-token window) | 1.70 ms/token | 0.78 ms/token | 2.2x |
| `full` architecture (random weights, 256-token window) | 28.9 ms/token | 3.2 ms/token | 9.2x |

The `full` numbers use random weights, since there is no trained full checkpoint yet, but the speed doesn't depend on the weights. The longer window is why the gain is so much bigger there.

**Tests.** New `tests/test_kv_cache.py`: feeding a window in pieces through the cache gives the same logits as one forward pass; the cache refuses to grow past `block_size`; `generate(use_cache=True)` gives exactly the same tokens as before while the window has room, with and without top-k; past the window, every step's logits equal a plain forward pass over the context the half-window rule picks, including a prompt longer than the window; long cached samples equal sampling from that rule by hand; the trained checkpoint writes the same first window of text with and without the cache; and `sample.py --kv-cache` runs. One test streams 30 tokens through both the PyTorch cache and a browser engine session and checks the probabilities match after every token, through two rebuilds of the window, so the two implementations can't drift apart. Getting the mask offset wrong, or keeping one token more than half the window, makes several of them fail, which I checked by making each change. 93 tests pass.

**Next.** `app.py` still calls `generate(idx, 1)` once per token, which reruns the whole window every time. Moving it onto `next_logits()` would make the Gradio app faster too, though its samples past the first window would change.

## 2026-11-19: BPE checkpoints in the Gradio app

**What changed.** `app.py` was the last part of the project that only worked with the character model: it built a `CharTokenizer` from the checkpoint by hand and looked up `tok.itos` for each new token. Now it takes `--ckpt` (or the `GPT_CKPT` environment variable, which is easier to set on a Hugging Face Space), rebuilds the tokenizer with `load_tokenizer`, and works the same with either kind of checkpoint. The page's blurb is worked out from the loaded model, so a BPE model says "one token at a time" and gives its own parameter count.

**Streaming text a token at a time.** A byte-level BPE token can be half of a character. An emoji is 4 bytes, and with only 512 tokens its bytes usually land in separate tokens, so decoding each token on its own would show U+FFFD for a moment. Both tokenizers now have `decoder()`, the Python version of the streaming decoder `web/tokenizer.js` already had. `push(id)` returns only the characters that are complete, holding back any unfinished bytes (it uses Python's incremental UTF-8 decoder), and `flush()` returns what is left at the end. Joined together, the output is exactly `decode(ids)`, even for broken byte sequences.

**Length in characters.** The slider still says "Length (characters)", and it now means that for both models: the loop keeps sampling until enough characters have been written, rather than a fixed number of tokens. The page gets an update every 8 new characters, as before. Prompt cleaning depends on the tokenizer: the character model drops characters it doesn't know, the BPE model reads bytes and keeps the prompt as typed.

**Checking it.** The BPE checkpoint behind `docs/bpe.html` isn't committed, so I trained a short one (`--tokenizer bpe --max-iters 600`, 1.4 minutes, validation loss 3.28 per token) just to run the app. Served through Gradio and called with `gradio_client`, a 300-character request with a rose emoji in the prompt came back in 34 updates, with exactly 300 new characters and no U+FFFD. For 600 characters from `ROMEO:\n`, that BPE model took 316 sampling steps against 600 for the character model (0.6 s against 1.1 s on the 2-core CPU, though the two models aren't the same size). With the default checkpoint the app still writes exactly what the old loop wrote for the same seed.

**Tests.** New `tests/test_app.py`: the app module imports without Gradio, since Gradio is only imported when the page is built; prompt cleaning for both tokenizers; the streaming decoder gives exactly `decode(ids)` for 300 random id sequences per tokenizer; an emoji pushed as four separate byte tokens comes out as three empty strings and then the whole emoji; the character app gives the same text as the old loop for a fixed seed, with an update every 8 characters; a BPE model's output is the prompt plus `decode()` of the sampled tokens; and the blurb matches the model. 84 tests pass.

**Next.** Every BPE sub-step on the roadmap is now done. The next roadmap item that fits a CPU is training on a different dataset.

## 2026-11-18: A BPE version of the demo page

**What changed.** The page's text used to be written for the character model, and yesterday's BPE page still said "65 characters", "next character" and "the 64 characters it can see". Now `export_web.py` writes the wording from the checkpoint. `web/template.html` has `{{placeholders}}` for every sentence that depends on the model, and `page_text()` fills them: the lede, the "Next letter" button (now "Next token" for BPE), the guesses and attention captions, the about section and the whole spec table. The parameter count, layers, heads, width and the "N times smaller than GPT-3" figure are all worked out from the model, so they can't go stale. The placeholders are filled before the scripts and weights go in, and the export fails if one is left unfilled.

**Numbers that need the text.** A BPE page gives its context as "64 tokens, ~120 characters" and shows bits per character, which is the number that can be compared with the character model. Both come from running `evaluate_text` over the validation split while exporting; the whole BPE export takes about 4 seconds. If the dataset can't be read, the page simply leaves those numbers out. The training row is built from three new fields `train.py` now saves (`max_iters`, `minutes`, `hardware`). The minutes are only shown if the saved step is the last one, because otherwise they don't cover the whole run. The committed checkpoint predates these fields, so its row is kept as a constant.

**Attention strip.** For the character model the strip is a 16-column grid of square cells. A BPE token can be ` Gloucester`, so on a BPE page the strip now flows like text: each cell is as wide as its token, and only the tokens actually in the window are shown, not empty placeholders. The guesses column is also a little wider. All of this is behind a `tokens` class on `<main>`, so the character page's layout doesn't change.

**Checking the character page didn't change.** The rebuilt `docs/index.html` differs from yesterday's only in the six new CSS lines that apply to BPE pages. The weights, sample and every word of text are byte for byte the same. `test_export_builds_a_fused_page` now also checks that the exporter rebuilds the committed `docs/index.html` exactly, so the page and the code can't drift apart.

**Publishing it.** I retrained the BPE model (`--tokenizer bpe --max-iters 5000 --eval-interval 500`). It gave exactly the same losses as before at every eval step (best validation loss 2.838), since the seed is fixed. It took 13.9 minutes this time, against 11.1 before, because I was editing and running checks alongside it. The page records the 13.9, rounded to 14 min. The export measured 1.88 characters per token and 2.177 bits per character, the same as the comparison table. `docs/bpe.html` is 2.5 MB. In headless Chromium with a seeded `Math.random`, it wrote 600 characters with no errors and no U+FFFD. The strip showed 42 tokens, none of them cut off, and guesses like `What` were shown whole. The character page gave the same results as before.

**Tests.** New `tests/test_export.py` checks that `page_text` fills exactly the placeholders the template has, for both tokenizers; that the character wording is unchanged sentence by sentence, with no "token" anywhere in its body; that a BPE page talks about tokens and has none of the character text left; that the BPE page without validation stats drops those numbers cleanly; and that `training_summary` leaves out the minutes when the best step wasn't the last. The BPE export test now passes `--data` and checks for the bits per character row. 76 tests pass, up from 71.

**Next.** `app.py` is the last part of the project that only runs the character model.

## 2026-11-17: The browser engine runs BPE checkpoints

**What changed.** `export_web.py` used to refuse anything but a character-level checkpoint. Now it stores the checkpoint's tokenizer state in the page next to the weights and inlines `web/tokenizer.js` before `web/engine.js`. `createGPT` builds the tokenizer from that state, so the same engine runs either model. It still reads older exports that only stored the character list. `python export_web.py --ckpt checkpoints/bpe/ckpt.pt --out docs/bpe.html` now builds a working BPE page. `docs/index.html` stays the character model.

**The page, token by token.** The page used to look up `gpt.chars[id]` everywhere. Now it asks for `gpt.piece(id)`, the text of a token. A BPE token can be several characters, so inside a longer token a space shows as `·` and a newline as `↵` (` the` becomes `·the`). The length setting still counts characters, not tokens, so "600 characters" means the same for both models. An empty prompt used to start from id 0, which is the newline for the character model but the byte 0x00 for BPE. It now starts from whatever ids a newline encodes to, which is still id 0 for the character model.

**Characters split across tokens.** BPE here is byte-level, so an emoji (4 bytes in UTF-8) can come out as several tokens, and decoding each token on its own gives U+FFFD for every partial byte. I added `decoder()` to both JavaScript tokenizers. Its `push(id)` uses a streaming `TextDecoder` that holds back unfinished bytes and only returns whole characters, and the page writes generated text through it. Joined together, what it returns is the same as `decode(ids)`.

**Checking nothing changed for the character model.** The rebuilt `docs/index.html` has the same weights, bit for bit, and the same sample on load. I loaded the old and new pages in headless Chromium with the same seeded `Math.random` and ran the same steps on both: write 600 characters, 5 single steps, clicking a guess, a blank prompt, and a prompt with `@` and an emoji. The written text, the status line, the guess labels and the attention strip were identical every time.

**Trying it with a real BPE model.** The BPE checkpoint isn't in git, so I retrained the `small` config with `--tokenizer bpe` for 5,000 steps (best validation loss 2.838, the same as last time; 14.3 minutes because the tests were running alongside it). Its page loaded, wrote 600 characters, and showed guesses like `·that` and `'s`. A prompt with an emoji came back whole on the page, with no U+FFFD in any generated text. In Node, generating 1,000 tokens took 1.54 ms per token for the character model and 2.17 ms for BPE. BPE is slower per token because its output layer is 512 wide instead of 65, but each token is 1.86 characters, so it writes about 860 characters a second against 650.

**Tests.** `tests/test_engine.py` now checks the engine on a small BPE model: the logits match PyTorch, `encode` gives the same ids as `tokenizer.py`, an empty prompt starts from the newline's ids, and streaming ids that split multi-byte characters gives exactly `decode(ids)` with no U+FFFD. I checked that last test catches a broken decoder by swapping in the per-token one. The character tests now also cover old exports with only a character list, dropping unknown characters from prompts, and the committed checkpoint starting from id 0. A new test exports a small BPE checkpoint and checks the page's tokenizer state and sample. 71 tests pass, up from 68.

**Next.** The page's text still describes the character model ("65 characters", "next character", "the 64 characters it can see"), and the attention strip's cells are sized for one character, so longer tokens are cut off. Fix both, then publish a BPE page next to the character one.

## 2026-11-16: The tokenizers in JavaScript

**What changed.** New `web/tokenizer.js` has both tokenizers in plain JavaScript. `createTokenizer(state)` takes the same state object `tokenizer.py` saves in a checkpoint (`{type: "char", chars}` or `{type: "bpe", merges}`) and gives back `encode`, `decode`, `vocabSize` and `piece(id)`, the text of a single token, which the demo will need for its labels. The BPE encoder works like the Python one: split the text into chunks, turn each chunk into UTF-8 bytes, then keep applying the earliest-learned merge among the adjacent pairs until none is left. Chunks are cached, since the same words come up again and again. This is the first half of putting the BPE model in the browser demo. The page itself is unchanged for now.

**Getting the ids to match exactly.** Two small differences between Python and JavaScript would have given different tokens:

- The chunk pattern uses `\s`, and the two languages disagree about what counts as whitespace. Python's `\s` matches U+001C to U+001F and U+0085, JavaScript's doesn't, and JavaScript's matches U+FEFF (the byte-order mark), Python's doesn't. So `tokenizer.js` spells out Python's set by hand. It also uses the `u` flag so an emoji counts as one character, not two UTF-16 halves.
- `TextDecoder` drops a byte-order mark at the start of the text by default, and Python's `decode` keeps it. Passing `ignoreBOM: true` keeps it.

Leaving out either fix makes the new tests fail, which I checked by undoing each one in turn.

**Tests.** Added `tests/test_web_tokenizer.py` (with a small Node helper, `tests/run_tokenizer.js`). It checks that the JavaScript chunks are the same as `CHUNK_PATTERN.findall` on awkward text, including every whitespace character Python knows about; that BPE ids, decoded text and the text of every token match Python; that decoding cut-off multi-byte characters and 600 random id sequences puts U+FFFD in the same places as `errors="replace"`; that the character tokenizer matches, including the error for unknown characters; and that a 512-token BPE learned from the training split gives exactly the same 575,806 ids as Python over all 1,115,394 characters of Tiny Shakespeare. 68 tests pass.

**Speed (Node 22, 2-core CPU).** Encoding the whole dataset takes 127 ms the first time and 74 ms once the chunk cache is warm, against 175 ms in Python. Decoding it back takes 21 ms. A prompt-sized string is under a millisecond, so encoding won't be noticeable in the page.

**Next.** Export a BPE checkpoint with its merges into `docs/index.html` and change the demo to show tokens instead of characters in its probability list and attention map.

## 2026-11-15: Characters vs BPE, measured in bits per character

**What changed.** New `evaluate.py` scores a checkpoint on the whole validation split instead of random batches. It slides the 64-token window over the text, adds up -log p for every token exactly once, and reports loss per token, bits per token and bits per character. Bits per character is the number that matters here: a BPE token is about two characters, so its loss per token is naturally higher and can't be put next to the character model's. Dividing the total bits by the number of characters puts both on the same scale. Give it several checkpoints and it prints one table. `--stride` makes the windows overlap so every token gets more context, at the cost of more compute.

**Fixing the split first.** `train.py` used to tokenize the whole text and then take the first 90% of the tokens for training. For characters that is fine, but for BPE the boundary landed at a different character than for the character model, and the BPE merges were learned from the full text, validation part included. Now the text itself is split (new `split_text` in `data.py`) and each part is encoded separately, and BPE learns its merges from the training text only. For the character tokenizer the tensors are exactly the same as before, so `checkpoints/ckpt.pt` is still a fair baseline. Because the merges no longer see the validation text, they compress it a bit less: 1.88 characters per token on the validation split, against 1.94 over the whole dataset.

**The comparison.** I trained the `small` config with `--tokenizer bpe --max-iters 5000 --eval-interval 500`, the same number of steps as the committed character model, on the 2-core CPU. It took 11.1 minutes, though that is a little inflated because I ran the tests alongside it for part of the run. Best validation loss was 2.838 nats per token at step 5000. On the full validation split (111,540 characters):

| | Characters | BPE, 512 tokens |
|---|---|---|
| Parameters | 816,705 | 931,584 |
| Validation tokens | 111,539 | 59,400 |
| Context window | 64 characters | ~120 characters |
| Loss per token | 1.6126 | 2.8339 |
| Bits per character | 2.327 | 2.177 |
| Bits per character, `--stride 16` | 2.272 | 2.151 |

So BPE comes out 6.4% better per character. It isn't a perfectly controlled result: the BPE model has 14% more parameters (512-row embedding and output layers instead of 65), and with the same 64-token window it sees about twice as much text, which is half the reason to use BPE in the first place. It also overfits sooner. At step 5000 the gap between train and validation loss was 0.47 nats per token for BPE (about 0.25 per character), against 0.21 for characters, because the same text gives it half as many training tokens. The BPE sample in `results/train_log_bpe.txt` still has made-up words and no real sense.

**Tests.** Added `tests/test_evaluate.py`: every token is scored exactly once for different lengths and strides; the default stride matches a plain back-to-back window loop; `--stride 1` matches predicting each token one forward pass at a time; a model with a zeroed output layer scores exactly log2(65) bits per character; bits per character divides by characters, not tokens, for BPE; the evaluation doesn't leave the model in eval mode; splitting the text gives the same character tokens as the old token split; and the committed checkpoint's full-split loss is within 0.05 of the loss saved at training time (it is 1.6126 against 1.6017).

**Next.** The browser demo is still character-level. Porting the BPE encoder to `web/engine.js` would let the demo use the better model.

## 2026-11-14: A byte-pair encoding tokenizer, written from scratch

**What changed.** `tokenizer.py` now has a `BPETokenizer` next to the `CharTokenizer`. It is byte-level: the starting vocabulary is the 256 possible bytes, so it can encode any text, including characters it never saw in training. Training counts every adjacent pair of tokens in the text, turns the most frequent pair into a new token, and repeats until the vocabulary reaches the size asked for. Before counting, the text is split into chunks (a word with its leading space, a run of digits, a run of punctuation, a run of whitespace), and merges never cross a chunk boundary, so no token is half of one word and half of the next. Each distinct chunk is processed once and weighted by how often it appears, which is why training is quick. Encoding applies the learned merges in the order they were learned, which gives exactly the tokens training built.

**Using it.** `python train.py --config small --tokenizer bpe` learns the tokenizer from the training text and saves it inside the checkpoint, and `sample.py` now rebuilds whichever tokenizer a checkpoint was trained with. Character-level stays the default, so `checkpoints/ckpt.pt`, the browser demo and `app.py` are unchanged. `export_web.py` now refuses a BPE checkpoint with a clear message, because the JavaScript demo only has a character tokenizer.

**Why not tiktoken.** The roadmap item said `tiktoken`, but its GPT-2 vocabulary has 50,257 tokens. At this model's embedding size of 128, the token embedding and output layer alone would come to about 12.9M parameters, more than 15 times the 0.82M of the whole current model, trained on only 1 MB of text. A small vocabulary learned from Shakespeare itself fits this model much better, and writing it by hand keeps to the spirit of the project.

**Numbers (measured on a 2-core CPU).** With 512 tokens (256 merges), learning the tokenizer from Tiny Shakespeare takes about 7 seconds and encoding the whole dataset about 0.2 seconds. The 1,115,394 characters become 575,345 tokens, 1.94 characters per token, so the 64-token context window now covers about twice as much text. The `small` model grows from 0.82M to 0.93M parameters because of the larger embedding and output layers. The first learned pieces are ` t`, `he`, ` a`, `ou` and ` s`; ` the` is the 12th merge, and whole words such as ` good` follow later.

**Tests.** Added `tests/test_tokenizer.py`: lossless round trips on text with accents, CJK characters, emoji, tabs and Windows line endings; the chunk pattern always covers the whole text; the first merge is the most frequent pair; training is deterministic and stops when nothing is left to merge; encoding reproduces training merge by merge; no token crosses a word boundary; and tokenizers load back from a checkpoint, including the old character-only format.

**Next.** Train the `small` model with BPE and compare it with the character model. Loss per token is not comparable between the two, so the comparison has to be in bits per character.

## 2026-11-13: All attention heads in one matrix multiply

**What changed.** Attention used to run a Python loop over four `Head` modules, each with its own key, query and value `Linear`, and then concatenate the results. `MultiHeadAttention` now has a single `Linear(C, 3C)` that produces the queries, keys and values for every head in one product. The output is reshaped to `(B, n_head, T, head_size)` so the heads become a batch axis, and the scores, mask, softmax and weighted sum run for all heads at once. The math is the same, and the parameter count is still 816,705.

**Old checkpoints.** `checkpoints/ckpt.pt` was saved with the per-head keys (`blocks.{l}.sa.heads.{h}.query.weight` and so on). `GPT.load_state_dict` now runs `upgrade_state_dict`, which stacks those into `blocks.{l}.sa.qkv.weight` in the order `[query; key; value]`, with head `h` owning rows `h*32:(h+1)*32` of each part. It also drops the per-head `tril` masks, which are no longer saved: the mask is a non-persistent buffer rebuilt from `block_size`. The committed checkpoint was left as it is and loads with strict key checking.

**Browser demo.** `web/engine.js` now does one `3C x C` matrix-vector product per layer and slices each head's q, k and v out of it. If it is given an older export with per-head weights, it packs them into the same fused layout first. `export_web.py` now exports from the loaded model instead of the raw checkpoint, so the page always gets the fused layout, and it seeds before building the model so the sample shown on load stays the same. The rebuilt `docs/index.html` has the same weights (bit for bit, just regrouped), the same sample, and generates exactly the same text as before.

**Tests.** Added `tests/` with pytest:

- the batched model matches the original per-head model (kept in `tests/legacy.py` as a reference) to within 1e-5
- converting old to new and back is lossless, and loading does not modify the caller's dict
- the committed checkpoint loads and gives the same logits as the per-head model
- the causal mask still hides future tokens
- the JavaScript engine matches PyTorch for both weight layouts, and on the real checkpoint

**Speed.** Measured on a 2-core CPU, one AdamW training step: the `small` config went from 143.5 ms to 124.8 ms (1.15x), and the `full` config at batch size 8 from 1,166 ms to 1,122 ms (1.04x). The gain should be larger on a GPU, where one large kernel replaces many small ones, but that is not measured yet.
