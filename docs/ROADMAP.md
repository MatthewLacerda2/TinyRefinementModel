# Roadmap — after two finished base runs

Status (2026-12-01): the model is the **plain transformer** (`trm/model/plain.py`; 8 × 960,
Muon, WSD as run 002 trained it). Depth recurrence is retired
(`docs/findings/2026-09-12-depth-recurrence-is-suppressed-not-exploited.md`). Two base
runs have trained to their budget:

| run | tokens | LAMBADA acc / ppl | record |
|---|---|---|---|
| 001 | 5.0B | 0.2036 / 301 | `docs/findings/2026-09-28-the-first-finished-base-model-misses-lambada-by-its-mix.md` |
| 002 | 7.5B | 0.2668 / 101.3 | `docs/findings/2026-11-17-the-smol-mix-base-reaches-0267-on-lambada-and-still-misses-the-gate.md`, card `docs/registry/run_20261107_011942.md` |
| GPT-2-small | — | 0.3256 / 40.06 | the alarm line (`CLAUDE.md`, "The base-model bar") |

Both were registered against LAMBADA and both verdicts (KILL) stand as registered. 002 is
the best base model here and the control for the next research line.

**002's alarm does not hold the next line (the owner, 2026-12-01).** It scored 0.059
below GPT-2-small. The owner agreed to read the miss as budget and kind of text, not a
bug, and that the rule should change: the registered prediction (0.26)
was right, open-web loss is 0.09 nats from GPT-2's, and LAMBADA is fiction where no bucket
of the corpus is. The finding says this evidence hints and does not prove; the quality
panel (#638) is what replaces the reading. The same day the bar itself changed: the owner
wants GPT-2's level of quality, not GPT-2's kind of model, so LAMBADA became the alarm
and the panel the judge.

## How this is tracked

This doc is the **narrative and the order** — the why, the stages, the gates. Per-item
state lives in **GitHub issues**; the rules that rank them (type tiers, unblockers first,
the idle card goes to `gpu` items, the base-run gate) live in `CLAUDE.md`, and
`python -m instruments.queue` computes the ranking. The order of work, per the owner:
first the repository (readable, lean, guarded by automation, rules that leave Claude no
ambiguity), then the tools (to code, research, investigate, and log), then the model.

## The order from here (agreed with the owner, 2026-12-01)

The card runs one job at a time, so the order is the plan. Each step says why it sits
where it does; when a reason stops holding, the order changes here, in a PR.

1. **Measure 002.** Tools: they change nothing about the model.
   - **#637, the tokens-to-loss curve**: a short decay on a copy of each of 002's
     snapshots, each endpoint scored (about 2–3 card-days). It leads because the
     accordion's first question is "002's quality with fewer tokens": if 002 itself could
     have stopped early, growth would win for free, so the control has to be the curve,
     not one endpoint. It also sets the token budget of every later run. **Its decays
     wait for the owner's go** (2026-12-01: other priorities first; recorded on #637).
   - **#638, the quality panel**, on GPT-2-small, SmolLM2-135M, 001 and 002. Its Python
     pass rate says whether 002 is off the floor at all. Its numbers become the bar's
     reference numbers.
2. **The accordion line** (#620): grow the model, then prune it — #621 → #622 → #623 →
   #624. It is the one item that gets more expensive by waiting: its control is 002
   (227 h of card, already paid), and that control holds only while recipe and data stay
   as 002 ran them. New data or a training-path change first would cost another base run
   just to have a control. The fairness rules are in #620.
3. **The dataset, then base run 003.** The CPU lane works on it beside steps 1–2, since
   it touches no arm: file filters (#639), filtered off-the-shelf buckets (#434), a
   fiction source. On the card after the accordion: short branch-and-decay pairs choose
   the diet (#544). Then one base run with the best data, and with growth if step 2
   earned it. The owner launches it.
4. **RL post-training** (#29), from run 003: the model learns to code by coding, against
   tests, with no model judging the answer. The *loop* waits for a base with something to
   elicit; the *world* does not — the task generator, the sandbox and the pass@k readout
   exist (`trm/rl/`, `instruments/python_world.py`). The loop's first question, at what
   share of code pretraining the initial pass rate leaves the floor (#441), is a matched
   pair of its own; step 1's panel only says where 002 stands.
5. **Optimization is not a stage.** Training-path work lands only under #620's rules
   (bit-identical on the card, or behind an off-by-default flag). The one item on a
   critical path is #636: rollouts dominate RL compute, and KV-cached generation is only
   1.4× the window path today. It is inference-only, so it touches no arm.

**Not placed yet**, the owner places them: extending the context (#435, train short then a
brief phase at a longer window) and SFT into a chat model (#436).

## Before any base run (the `base-gate` label)

The test for what must land before a launch is in `.claude/skills/training-runs`, "Before
a base run". In practice it has been: fixes that change the weights, telemetry (a log the
run did not write cannot be recovered from its checkpoints), speed and memory, the
recipe, resuming after a reboot.
`gh issue list --label base-gate` is the checklist; it has to be empty, or its leftovers
waived by the owner by name. The run goes through `make launch` against its spec in
`experiments/base/specs/`, and the owner authorizes it.

## Explicitly NOT planned
- bf16 *compute*: no tensor-core bf16 on Turing — f16 compute policy stands.
- Reviving the cross-window hunch with **soft auxiliary bonuses**: a bonus on the
  main loss for using an *optional* memory is what the gradient rejected twice
  (see finding); don't throw compute at a mechanism the data refused. The line:
  a *dedicated supervised target* that cannot be minimized without the slot is
  NOT this — that's the legitimate non-bypassable path the latent-scratchpad bet
  (#38) uses. Bonus = dead; grade = allowed.
- Chasing Chinchilla token counts as a target: it's a compute-allocation result,
  not a quality threshold; for a fixed model size it prescribes nothing.
- **Long-context / serving attention work — MLA, Kimi Delta Attention (gated linear
  attention), LatentMoE**: not killed, *scale-conditional*. Each pays only where
  sequence length dominates compute or KV-cache bytes are the constraint. At
  MAX_SEQ_LEN 512 attention is ~8% of block FLOPs (#291, which killed chunked
  attention for exactly this reason), the KV cache generation now has (#153) is small at
  this window, and MoE at 138M dense params on 6 GB is not a trade that exists. Revisit
  if the context widens (#435) or the champion is ever served. **NoPE**, from the
  same Kimi K3 list, is scale-free and is filed as an idea (#444) rather than
  ruled out here.

## Graveyard
Killed ideas and closed post-mortems, with reasons, so they stay dead. New
tombstones land here — rule 5 of the working agreement sends every non-novel
result that killed or gates something to this section, one line each, linking
its PR.

- **A deep-narrow shape for the next base run (#433)** — not adopted 2026-10-09 by the
  owner; the base run stays 8 × 960. MobileLLM and SmolLM2 favour depth at equal
  *tokens*; on the 2060 we pay in *wall-clock*. Real loop, batch 2, `profile_step --pace`:
  8 × 960 13.08 s per opt step (arena peak 3757 MiB), 10 × 960 15.82 (4402),
  21 × 640 17.17 (4515), 27 × 576 19.88 (4821, ~60 MiB from the limit), 30 × 576 does
  not fit. 27 × 576 has 8 × 960's parameters at 1.52× the time per token, so a
  fixed-length run reads about a third fewer tokens and has no room left for telemetry.
  **Not killed:** whether depth beats those tokens on our card is an `architecture`
  pair, never measured.

- **Moving the micro-step's decisions onto the device (#411, stage 2)** — not built
  2026-10-09, closed at stage 1 (PR #418, ~1%, merged as a cleanup). The idea: run the
  finiteness check, the loss-scale update, the grad-guard ceiling and the non-finite
  skip on the GPU, so the host reads one small state per opt step instead of loss and
  grad norm every micro-step. Its ceiling, measured before building by replacing every
  per-micro-step readback with a constant (`profile_step --pace`, 8 × 960, batch 2):
  13.91/14.08 → 12.83/12.81 s per opt step, **8.4%**, against a pre-registered 8% bar.
  A real version adds device work back and would land at ~7%; it would also move the
  guard EMA from f64 on the host to f32 on the device (a rare clip can flip) and put
  the scaler and the skip inside the jitted hot path, where #533 already cost us once.
  **Worth reopening if** the readback's share grows: a smaller model, a faster card, or
  more host work per micro-step. Re-measure the ceiling first, the same way (#411's
  last comment has the two-line probe).

- **SFT-on-plateau flip** — removed 2026-09-16 (#323), non-novel. The one time it
  fired, at opt step 5,055 of #157's 30,518, it killed that launch (CE 3.31 → 8.57,
  then the optimizer rebuild OOM'd); #157 was rewound past it and continued. The product is a base model; a fine-tune warm-starts
  from a stored champion in its own run. The plateau detector stays, as a report.
  Apparatus `instruments/sft_switch_smoke.py` and `tests/core/test_sft_autoflip_guard.py`
  removed with it, and the supervisor's plateau kill that guarded it.

- **Depth recurrence as the live architecture bet** — KILLED 2026-09-12. It works
  on sequential composition (`plan-a-depth-recurrence-works`, unretracted) and is
  *actively suppressed* on language: +0.003454 nats on code and nothing on prose or
  math, for 1.875× compute; the second refine pass costs 5.7 nats at 0.66B and
  nothing at 3.99B; the trained gate routes to 6 of 960 channels on prose. Post-norm
  bounds the activation blow-up (#235) and does **not** rescue it (#238, KILL). On
  the tree task the mechanism was designed for, depth 1 already solves every nesting
  level the setup can learn (#246). Full record:
  `docs/findings/2026-09-12-depth-recurrence-is-suppressed-not-exploited.md`.
  **Not killed:** the mechanism on tasks that need cumulative computation.
  `experiments/depth/eval_refiner_finetune.py`, the Stage-2 transfer probe this
  answered, removed 2026-09-16 (#321); `experiments/depth/playground.py`, the
  by-eye depth-sweep generator nothing ran any more, removed 2026-09-16 (#314).

- **Zero-initialising the attention output projection (#361)** — not adopted 2026-10-04
  by the owner, knob `ZERO_INIT_ATTN_OUT` removed with #292's merge. The 512-step pair
  (PR #538) leads by 1.5 nats at step 8, crosses at ~270 and ends 0.086 val CE worse
  (3 seeds); its tokens-to-5.85 bar said KEEP only because 5.85 falls in the first
  quarter of the run (#547). Full record:
  `docs/findings/2026-10-04-zero-init-attention-output-starts-fast-and-ends-worse.md`.

- **The refiner and the reasoner as code** — removed 2026-10-04 (#292), once a plain
  base run (`run_20260920_191351`) replaced the 4B refiner champion. Both had stayed
  only as checkpoint loaders. The reasoner's cross-window hunch was inert from the start
  (`docs/findings/2026-06-13-cross-window-hunch-inert.md`). Gone with them: the
  `MODEL_ARCH` selector and every refiner/reasoner knob, the model contract's depth,
  carried-state and auxiliary-loss hooks (and the data loader's document-boundary flag
  that fed them), `experiments/depth/` and `experiments/scratchpad/` code (their
  `specs/` stay as the record their findings cite), the depth-only instruments and
  their guards, and the six metrics columns only those arches filled. A retired card's
  weights still load from its SHA-pinned commit.

- **Chunked (blockwise) attention on the live block** — KILLED 2026-08-03, apparatus
  removed 2026-09-15 (#291). Measured on the card against stock
  `dot_product_attention` at seq 512: +1.1% peak memory, +13.3% wall-clock, both
  gates failed — one score matrix is ~15 MB against a ~4.6 GB peak and remat already
  recomputes it. Its last reason to exist ("re-test if #23 widens the context") died
  when #23 closed wont-fix on 2026-07-24. Not novel (flash-style blocking is settled);
  the #66 PR is the record. `trm/model/attention.py`, the `chunked` branch, the
  `CHUNKED_ATTENTION` flag and `tests/core/test_chunked_attention.py` went with it.

### Post-mortems (non-novel; full record in PR history, guards in the tests)
- **double-applied attention scaling** (pre-June 2026): q was pre-scaled by
  1/√head_dim on top of `dot_product_attention`'s own scaling, and it survived weeks
  of training and log analysis — a scaled-twice softmax still trains, just worse.
  Only a reference-numerics test caught it. Guard:
  `tests/core/test_attention_numerics.py` (an independent naive recomputation of
  the score math, the one detector class that finds this kind of bug).
- **slot-future-leak** (2026-06-11, fixed f24f238): the v1 latent-scratchpad slots
  leaked future tokens into past predictions — a bidirectional summary exposed to
  causal decode positions, the textbook non-causal-path bug. Pre-fix "depth lowers
  CE" readings were leak bandwidth, not refinement (see the hunch-inert finding's
  pre/post contrast). Guards: both causality tests in `tests/core/test_model_invariants.py`.
- **cosine halting on the serial scratchpad — raw-latent signal** (#39, 2026-07-15,
  PR #96, closed unmerged; this line is the record): halting the write loop at the
  first slot with cosine(s_k, s_{k−1}) > τ cannot trade writes for accuracy. On an
  identity-tail split (oracle 3.25 writes against the fixed 4), 3 seeds: τ ∈ {0.5,
  0.7} do save (3.30 / 3.48 writes) but cost 0.14–0.17 accuracy (≈3–4σ_pooled), and
  every τ ≥ 0.98 holds accuracy while saving nothing (≥3.99 writes). Two crumbs
  worth keeping. (a) Converged and computing steps overlap badly in raw-latent
  cosine (0.59–0.65 ± 0.24 vs ≈0.01 ± 0.18); the leading *hypothesis* is that the
  slot-index embedding keeps even frozen-value latents apart — unmeasured, and the
  labels there also fire on coincidental residue collisions (~11% of "converged"
  steps), so treat both distributions as indicative, not as measured cause. (b) The
  same signal read on the **grade logits** separates cleanly (≈0.86 vs ≈−0.14) and
  was never run as a halting rule — that became the re-scoped #39, killed next.
- **cosine halting on the serial scratchpad — grade-logit signal** (#39, 2026-07-23,
  closed negative-result; the #39 PR carries the run, log `aux_39_protocol.log`):
  the space fix worked exactly as far as the diagnostic promised, and still died on
  the pre-registered bars. On `variable_chain_task` with exact k_eff labels
  (halt_off, K=4, m=7, dim 64, 10k steps, seeds {0,1,2}, full-depth ceiling
  0.9963 ± 0.0042): the gate separated (+0.942 ± 0.064 converged vs −0.005 ± 0.401
  computing, ≈3.3 pooled σ), and the ladder trades far better than raw latents ever
  did — τ=0.90 saves 0.60 of 4 writes for −0.019 accuracy where the latent rule
  cost 0.14–0.17. But no τ on the pre-registered grid satisfied all three bars:
  corr(halt step, k_eff) — the primary, per-instance bar — peaked at **0.789 < 0.8**
  (τ=0.80), and accuracy-within-2σ never co-occurred with writes ≤ 3.5 (τ=0.99:
  0.9952 acc but 3.82 writes). Reading: grade-logit cosine measures *something real
  but rate-shaped* — it fires at roughly the right frequency without being right
  about *which instance* is done, exactly the failure #123's corr bar exists to
  catch. Both scratchpad spaces are now dead; the structural objection stands — a
  write-once scratchpad has no iterated state for a fixed-point detector. The one
  untried home is the refiner's depth loop, where the state genuinely iterates:
  #140, with the transferable lessons (readout space, exact labels, gate-then-
  ladder) written into it. **Apparatus removed 2026-09-16 (#321)**, for this kill
  and #123's learned-halting kill together: `HaltingScratchpadNet`,
  `variable_chain_task`, the halt arms, the grade-logit gate and ladder and the
  `--halting` flag in `experiments/scratchpad/harness.py`, and their six tests in
  `tests/apparatus/test_scratchpad_harness.py`. The non-halting scratchpad line stays.
- **time-blind refiner — no step signal** (#86 third arm, 2026-07-10, PR #97, closed
  unmerged; this line is the record): pre-registered on #86 before any result and run
  as the third arm of the time-signal grid (statetrack, dim 96, seeds {0,1,2}).
  Killed on the extensibility bar — by variance, not by mean: seeds 0/1 extended past
  the trained depth as well as sinusoidal (d16 0.752 / 0.772), while seed 2
  deterministically collapsed during depth-8 *training* (0.277 / 0.238, reproduced
  twice, same init and data), inflating σ_pooled until the +0.5σ/+0.9σ reading failed
  the ≥2σ bar; the run declined to launder a 0.69-accuracy crater as noise. Reading:
  the state alone suffices for the computation — the explicit step signal is a
  *training stabilizer* for deep recurrence, not a computational necessity. Caveat:
  measured on PR #97's branch, whose table control clamped explicitly (the #122
  control on main lets overrun detonate); the sinusoidal verdict was independently
  re-measured and landed via #122 — this arm never was. **The #138 rematch ran
  2026-07-24** (per-pass grading on both arms, GPU, log `aux_138_protocol.log`):
  the collapse mode is cured — 3/3 seeds train clean at d8, including this crater
  seed — but the stabilized arm still loses trained depth 8 by −0.027 (**5.9σ**,
  parity everywhere shallower), so the pre-registered kill bar fires and
  **sinusoidal stays the production signal**; #86's none-first preference order
  never activates. The same grid found the arm *length-extends better* than
  sinusoidal (+2.3σ at d16), reversing #122's assignment under per-pass
  supervision — the extension behavior belongs to the (signal × supervision)
  pair. Full record:
  `docs/findings/2026-07-24-time-blind-rematch-collapse-cured-step-signal-holds-d8.md`.

### Killed in the #10 triage (with reasons, so they stay dead)
- **per-token halting / ACT**: collapses at small scale — documented dead-end.
- **MoE / mixture-of-slots**: MoE keeps all experts resident → spends VRAM (scarce on
  6GB) to save FLOPs (abundant) — backwards for this card; slots are tied to the dead
  cross-window arch.
- **logit softcapping**: redundant with the q/k RMSNorm already in place; Gemma-2
  itself dropped it. Marginal stability knob, not a capability lever.
- **diffusion LM**: a different paradigm, not an add-on — adopting it abandons the
  depth-recurrence bet for a second project. (Its useful piece, multi-token
  prediction, was salvaged as #27.)
- **learned / meta optimizers + reactive LR**: fragile, poor-ROI; reactive global LR
  also fights golden-run determinism. Frontier pretraining uses fixed schedules
  (cosine/WSD) + Adam's per-parameter adaptivity — a proper decay schedule covers the
  real intent. Killed.
- **multi-token prediction**: NOT a dead-end, but **scale-gated** — the literature
  (Gloeckle et al.; DeepSeek-V3 at 671B) shows the benefit emerges at ~3B+ and is
  weak/absent for small models, and its inference-speedup payoff isn't our bottleneck.
  Out of the roadmap at 79.6M; reconsider only if we ever pass ~1-3B. The scratchpad
  line's text design (#89, `docs/design/scratchpad-on-text.md`) chose it as its
  target; it waits on this gate and on the accordion line (#620).
