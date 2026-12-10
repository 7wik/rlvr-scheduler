# RLVR Scheduler — Pipeline Design

Dec 6, 2026 · @Satwik

## Goal

Train a small LLM with GRPO to propose schedule repairs for the intraday reoptimizer, using the existing validator and scorer as the verifiable reward. Every component is swappable, so the pipeline is proven end to end on cheap pieces first and upgraded one piece at a time.

**Done by Friday:** a public repo with a before/after table on held-out instances, with SFT-only, RL-only and SFT+RL rows (parse rate, valid rate, normalized improvement vs. the CP-SAT optimum) and a README covering what worked and what didn't.

**Out of scope this week:** the agent version that calls the solver as a tool, larger models, one-off placement, and the dictation task.

## Roadmap at a glance

```mermaid
flowchart TD
    subgraph P1["Phase 1: intraday (this week)"]
        D1["Generate instances with the factory<br/>CP-SAT solves each once → cached answer key"] --> S["Smoke tier<br/>goal: the pipeline measures correctly"]
        S --> T["Tiny tier (0.5B, Colab T4)<br/>goal: the model learns at all"]
        T --> R["Real tier (1.5B–3B)<br/>goal: the results table"]
        R --> E1["Evaluate on intraday-test-v1 (held out)<br/>SFT only · RL only · SFT+RL vs baselines"]
    end
    E1 --> L{"Phase 1 review:<br/>what worked, what we changed"}
    L --> C["Carry-over list<br/>(the recipe Phase 2 starts from)"]
    subgraph P2["Phase 2: nurse re-rostering (later)"]
        D2["Generate nurse instances in the benchmark format<br/>CP-SAT solves each once"] --> M["Train fresh from the base model<br/>+ transfer run from the Phase 1 model"]
        M --> E2["Evaluate on public instances (INRC-II + absences, NRRP)<br/>never trained on · vs published best-known"]
    end
    C --> D2
    E2 --> P["arXiv write-up"]
```

**Goal of each level**

| Level | Goal | Done when |
| --- | --- | --- |
| Smoke | The pipeline measures correctly | no-op = 0, 0 ≤ hillclimb ≤ 1, cpsat = 1.0, nothing above 1.0, on every instance |
| Tiny | The model learns at all | reward, parse rate and valid rate rise during training; no-op rate tracked |
| Real | The Phase 1 result | results table on `intraday-test-v1`: SFT only, RL only, SFT+RL vs no-op, zero-shot, hillclimb, CP-SAT |
| Phase 2 | The method holds on a public benchmark | table next to published best-known scores, plus the transfer run |

**"Better than CP-SAT" is not the bar.** On coverage, CP-SAT returns the proven optimum, which defines 1.0, so no model can beat it there. Phase 1 succeeds if the model gets close to 1.0 with a high valid rate and beats hillclimb, especially on instances that need coordinated moves. Where an LLM can win over the solver is elsewhere, and these are Phase 2 / paper questions:

- **Speed:** one forward pass vs a solve that grows with instance size.
- **Scale:** larger instances where CP-SAT times out without proving optimality (score against `best_known`).
- **Generality:** one model across scheduling problems (the transfer run).

**Phase 1 → Phase 2 carry-over.** If Phase 1 falls short (for example below hillclimb, low valid rate, or RL-only collapsing into no-ops), we change the recipe, and every change that helps is recorded here. Phase 2 starts from this list rather than from scratch.

| Lever | Phase 1 default | Changed to (and why) |
| --- | --- | --- |
| Reward tiers | −1.0 / −0.5 / clip(improvement, −0.4, 1.0) | Unchanged in Phase 1. Finding: the tiers reward validity much more readily than coverage, and SFT + RL learned a shortcut (push breaks and lunches later and apart) that fixes spacing violations but sometimes deepens shortages. Valid 0.72 → 0.80 and improvement 0.11 → 0.23 on test, neither gain real. For Phase 2, consider a disruption term (`MovedCount`) and reward shaping toward coverage |
| No-op handling | no special penalty; no-op rate tracked | Unchanged. RL only collapsed to `END` within 13 steps (−1.0 parse failures make the 0.0 no-op the first winner), so Phase 2 must start RL from an SFT checkpoint; don't run RL from the base model |
| Prompt format | full staffing curve, rules from constants, cost formula | Unchanged. SFT `max_length` set to 2304 tokens, from the measured longest example (2,018 tokens; 1536 cut examples). Completion cap 128 tokens (longest target 110) |
| SFT data size | tiny: 50 instances | 500 instances, before any training (`data: train 500`): 50 gave only \~7 optimizer steps per epoch |
| Model size | 0.5B (tiny), 1.5B–3B (real) | Only the 0.5B tiny tier was run. SFT only (0.11) and SFT + RL (0.23) are far below hillclimb (0.985) on test; the `real` tier (1.5B–3B, larger test set for tighter CIs) is the next lever |
| GRPO settings | group size 4, KL β 0.02–0.04 | Group size 4, β 0.04, lr 1e-5, 200 steps, generation stops at `END`; step 0 is a checkpoint candidate (kept: step 100). Next: 8 answers per group, so good repairs appear more often |
| Curriculum | none (one size per tier) | Unchanged. Candidate for Phase 2: start with 1–2-move instances |

## Task framing

The model gets one reoptimization instance as text and outputs a list of moves. The pipeline applies the moves to the `Instance`, then lets `validator.validate()` and `scorer.score()` judge the result, so the model never grades itself.

**Input (prompt):** a compact text rendering of the `Instance`:

- Reoptimization time and interval length
- Per queue: weight and the required-vs-productive staffing for each interval from now on (current shortfalls highlighted)
- Per agent: queue, shift, fixed events, and their **movable** flexible activities with ids, types, current starts and durations (only those `Instance.is_movable()` allows)
- The policy rules, written once as short bullets

**Output (completion):** one move per line, then an end marker:

```
MOVE b_a3_1 10:45
MOVE l_a7 12:30
END
```

- An activity not listed keeps its published start.
- Only `MOVE` exists in v1. `DROP` and `PLACE` for one-offs come later.
- Times are HH:MM on the instance grid. Any time off the grid is a parse error.

**Apply step:** parsed moves turn into a revised `Instance` via `dataclasses.replace` on the moved activities, the same way the greedy solver builds `revised`.

**v1 simplification:** tiny-tier instances have no one-off requests and no VIP queue. That keeps the action space to "pick new start slots for breaks and lunches."

## Components

Six interfaces, each with a lightweight implementation for now and an effective one for later. A config names which implementation runs, so upgrading means editing the config, not the code.

**How the config picks components.** Each version is a class registered under a name:

```python
# registry.py
REGISTRY = {
    "policy":  {"mock": MockPolicy, "qwen-0.5b": HFPolicy, "qwen-1.5b": HFPolicy},
    "trainer": {"none": NoTrainer, "sft": TRLSFT, "grpo": TRLGRPO},   # thin wrappers over TRL
    "reward":  {"tiered": TieredReward},
}

def build(kind, cfg):
    spec = cfg[kind]                         # e.g. {"name": "grpo", "group_size": 4}
    return REGISTRY[kind][spec["name"]](**{k: v for k, v in spec.items() if k != "name"})

# run.py: never changes between experiments
cfg = yaml.safe_load(open(sys.argv[1]))
policy, trainer, reward = (build(k, cfg) for k in ("policy", "trainer", "reward"))
trainer.train(policy, reward, ...)
```

The YAML is the only thing you edit. Upgrading from the 0.5B to the 1.5B model is a one-line change:

```diff
 # configs/tiny.yaml
-policy:  {name: qwen-0.5b, lora_r: 16}
+policy:  {name: qwen-1.5b, lora_r: 16}
 reward:  {name: tiered}
 trainer: {name: grpo, group_size: 4, kl_beta: 0.02}
```

**One generic edit codec for every task.** `MOVE` (Phase 1) and `SET` (nurse re-rostering) are the same idea: the model lists only the edits to an existing schedule, and everything unlisted stays. So write the codec once, as an `EditCodec` driven by a small per-task schema, instead of a new parser per task:

```yaml
# tasks/intraday.yaml
verb: MOVE
fields:
  - {name: activity, type: id, from: movable_activities}
  - {name: start, type: time, grid: interval_minutes}

# tasks/nrrp.yaml
verb: SET
fields:
  - {name: nurse, type: id, from: nurses}
  - {name: day, type: int, range: [0, n_days)}
  - {name: shift, type: enum, values: [EARLY, LATE, NIGHT, OFF]}
```

- The generic part handles everything shared: rendering the instance, parsing lines, type checks (unknown id, off-grid time, out-of-range value, duplicates), the `END` marker, and parse-error rewards.
- A new task needs only three small adapters: `list_ids(instance)`, `apply(edits, instance)` and the task's validator and scorer. No changes to the parser, trainer or evaluator.
- SFT data uses the same schema: the solver's answer is diffed against the original schedule and written out as edit lines.

| Component | Contract | Lightweight (now) | Effective (later) |
| --- | --- | --- | --- |
| `InstanceSource` | `load(split) -> list[Task]`; each `Task` holds an `Instance` (the question, what policies may receive) and an answer key kept apart from it: cached `score_before` and `score_opt` | Seeded generator built on `tests/instance_factory.random_valid_instance`, capped at \~4–6 agents, no one-offs or VIP; frozen once in `data/intraday-v1/`: 500 train, 10 val, 50 test, loaded through `{path}` splits and never regenerated; keep only instances where `score_before > score_opt` | Larger instances, harder staffing spikes, one-offs and VIP |
| `Codec` | `encode(task) -> prompt`; `decode(text, task) -> Moves \| ParseError`; `apply(moves, task) -> Instance` | Generic EditCodec (MOVE lines, see below), strict line parser | JSON or tool-call output; more lenient parsing with an explicit penalty |
| `Reward` | `__call__(task, text) -> RewardBreakdown` (total plus each term, for logging) | Format + validity + normalized improvement (see Reward design) | Adds a disruption term, a violation-count gradient, length penalty |
| `Policy` | `generate(prompts, n) -> completions` | `MockPolicy`: random legal-looking moves, or a solver's answer rendered as text; then `Qwen2.5-0.5B-Instruct` | 1.5B–3B model with LoRA |
| `Trainer` | `train(policy, source, reward, cfg)` | TRL GRPOTrainer with LoRA (and TRL SFTTrainer for the warm start): group size 4–8, group-normalized advantages, KL penalty to the frozen base model, estimated cheaply per sampled token with the k3 estimator, no full-vocabulary KL; kl\_beta: 0 in the config turns it off (β ≈ 0.02–0.04; with LoRA the reference is the base with adapters off, so one extra forward pass, no second model copy) | TRL `GRPOTrainer` with `Reward`; tuned settings, larger groups, optional vLLM generation |
| `Evaluator` | `run(policy, split) -> metrics table` | Parse rate, valid rate, mean normalized improvement, % optimal, no-op rate | Adds per-policy-violation breakdown and sample dumps per checkpoint |

**Data flow for one training step:**

1. `InstanceSource` yields a batch of tasks.
2. `Codec.encode` turns each task into a prompt.
3. `Policy.generate` samples G completions per prompt.
4. `Reward` decodes, applies, validates and scores each completion.
5. `Trainer` computes group-normalized advantages and updates the policy.
6. Every N steps, `Evaluator` runs on held-out tasks and logs metrics plus a few raw samples.

The `MockPolicy` lets steps 1–4 and 6 run on a CPU in seconds, with no model, so the parser and reward get debugged before any training.

**Training stages and the SFT comparison.** Every task is trained three ways from the same base model, so the effect of SFT is measured, not assumed:

| Run | Stage 1 | Stage 2 | Question it answers |
| --- | --- | --- | --- |
| SFT only | \~1 epoch SFT on CP-SAT's optimal answers | none | How far does imitation get? |
| RL only (R1-Zero style) | none | GRPO from the base model | Can RL alone learn format and quality? |
| SFT + RL | \~1 epoch SFT | GRPO from the SFT checkpoint | Does the warm start help RL? |

- SFT data comes free: the CP-SAT optimum for each training instance, rendered with the same `Codec`. A `sft` trainer joins the registry, so each run is one config.
- Keep SFT short (about one epoch, and keep the checkpoint with the best held-out score); longer SFT can hurt generalization ([arXiv:2509.12235](https://arxiv.org/abs/2509.12235)).
- All three runs use the same held-out instances, seeds and eval budget, and report parse rate, valid rate and normalized improvement.
- Background: [Tulu 3](https://arxiv.org/abs/2411.15124) (SFT then RLVR), [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (R1-Zero skips SFT; R1 adds a cold start), [Chu et al. 2025](https://arxiv.org/abs/2501.17161) (SFT stabilizes format for RL).

**LoRA in both stages.** SFT and GRPO both train LoRA adapters, which keeps every run on a free T4. For the SFT + RL run, **merge the SFT adapter into the base weights first, then start a fresh LoRA for GRPO.** That way the KL reference ("adapters off") is the SFT model, not the raw base. Otherwise KL would pull the model back toward the base and undo the warm start.

## Reward design

The reward is tiered so the model learns in order: produce parseable output, then valid schedules, then better coverage. Each tier always beats the one below it.

| Outcome | Reward | Why |
| --- | --- | --- |
| Parse error (bad format, unknown id, off-grid time, activity not movable) | −1.0 | Format is learned first and fastest |
| Parses, but `validate()` returns violations | −0.5 | Worse than any valid schedule, better than garbage |
| Valid schedule | clip(improvement, −0.4, 1.0) | Always above invalid; 1.0 means CP-SAT optimal |

Improvement is normalized by what was possible on that instance, so rewards are comparable across easy and hard instances:

```latex
\text{improvement} = \frac{\text{score}_{\text{before}} - \text{score}_{\text{after}}}{\text{score}_{\text{before}} - \text{score}_{\text{opt}}}
```

- `score_before` is the published schedule's `score().total`, and `score_opt` is the CP-SAT result. Both are computed once per instance and cached, so training never calls the solver.
- A valid no-op (empty move list) scores 0.

**Why improvement is in the reward (design rationale).**

| Reward option | What the model learns | Verdict |
| --- | --- | --- |
| Validity only | Output `END` and move nothing: a no-op is always valid, so it scores full marks | Rejected: no pressure to repair anything |
| Optimal-or-nothing (1 only at the CP-SAT optimum) | Almost never sees a nonzero reward, so a 0.5B model gets no learning signal | Rejected: too sparse |
| Tiers + normalized improvement (chosen) | Format first, then validity, then quality, with partial credit for partial repairs | Dense enough to learn from, and aimed at the real objective |

- Normalizing by the optimum matters less for GRPO's gradients, since GRPO already normalizes rewards within each group. It is kept so the tiers stay strictly ordered (worst valid > invalid) and so metrics are comparable across easy and hard instances.

**Known risk, the no-op trap:** an empty answer is always valid and earns 0, which beats a risky invalid attempt at −0.5. The model may learn to do nothing. Track the no-op rate from the first run. If it climbs, the first fixes are an easier curriculum (instances where one or two moves reach the optimum) or narrowing the invalid penalty, before anything fancier.

**Decision:** keep the reward as is, with no large no-op penalty, and use the same reward for all three runs so the SFT comparison stays fair. The SFT warm start is the main defense against the trap. If the RL-only run collapses into no-ops, report it as a finding of the comparison rather than patching the reward for that run alone. Track no-op rate in every run.

**Every reward call returns a breakdown** (parsed, n\_violations, score\_after, improvement, total). Log these, not just the total, so you can tell why reward changed.

**When the optimum is unknown.** The reward does not truly depend on the optimum; it only needs a reference to scale against. The reference is a config option, `reward.reference`:

| Reference | When to use | Note |
| --- | --- | --- |
| `optimum` | Phase 1, small instances CP-SAT solves to proven optimality | Improvement 1.0 = optimal |
| `best_known` | Large instances; public benchmarks with published costs (NRRP) | Best of CP-SAT under a time limit, hillclimb, or the published cost; improvement can exceed 1.0 if the model beats it, so clip only for the reward, report the raw value |
| `bound` | Instances where CP-SAT returns a lower bound but no proven optimum | Measures the gap closed toward the bound; always ≤ 1 |
| `none` | No solver available at all | (before − after) / before, relative to the published schedule only |

- Training never needs the public benchmark's optimum: Phase 2 trains on instances from our own generator and CP-SAT model, and the public instances are only tested on.
- GRPO compares samples within each group, so the scale of the reward matters little for learning; the reference mainly keeps tiers ordered and metrics comparable.

## Config tiers and baselines

Three configs share one code path. Run `smoke` after every change, `tiny` to see learning, and `real` only after `tiny` works.

| Tier | Instances | Policy | Trainer | Runs on | Purpose |
| --- | --- | --- | --- | --- | --- |
| `smoke` | 10, tiny | `MockPolicy` | none (eval only) | CPU, < 1 min | Proves codec, reward and evaluator work |
| `tiny` | 500 train / 10 val (`data/intraday-v1/`) | Qwen2.5-0.5B-Instruct | TRL GRPO (LoRA), G=4–8, a few hundred steps | One GPU | Shows whether reward rises at all |
| `real` | Hundreds, larger | 1.5B–3B + LoRA | Same TRL trainer, KL, tuned | Bigger GPU | The result in the README |

**Baselines for the results table.** Your repo already has a ladder of solvers, so the trained model is judged against them, not in isolation:

| Policy | Expected normalized improvement |
| --- | --- |
| No-op (published schedule) | 0 |
| Base model, zero-shot | Likely mostly parse errors or invalid |
| `hillclimb` solver | Between 0 and 1; may reach 1.0 on small instances, so also report its % optimal per size bucket |
| Trained: SFT only | To be measured |
| Trained: RL only (no SFT) | To be measured |
| Trained: SFT + RL | To be measured |
| `cpsat` solver | 1.0 by definition |

`greedy` is left out of Phase 1: it never moves published breaks or lunches, only places one-offs, so on these instances it is identical to no-op. It returns if one-offs are added later.

The honest headline is where the trained model lands on this ladder. Beating the zero-shot base model is the minimum; approaching `hillclimb` would already be a solid first result.

**Final benchmark sets.** No public benchmark exists for intraday break and lunch reoptimization, so Phase 1 creates its own and freezes it; public credibility comes from Phase 2.

| Set | Phase | What it is | Role |
| --- | --- | --- | --- |
| `intraday-test-v1` | 1 | 50 generated instances in three sizes (small, medium, large), fixed seed, CP-SAT optima cached; generated once and never used for training or tuning | The headline benchmark for this week; published on Hugging Face with the generator seed |
| `intraday-val` | 1 | 10 separate generated instances | Checkpoint selection and tuning only, so the test set stays untouched |
| `intraday-train` | 1 | 500 generated instances (seeds from 10000), CP-SAT optima cached; raised from 50 before any training | SFT targets and GRPO prompts; never evaluated for the results table |
| INRC-II + absences | 2 | Standard public instances with absences added following Wickert et al. (2019) | Primary public benchmark |
| NRRP benchmark | 2 | 38 public instances with published costs | Secondary public benchmark |

- Freeze `intraday-test-v1` before any training starts, and record its seed and file hash in the README.

### Running on Google Colab

The pipeline must run end to end in a Colab notebook, so every tier can be tested there.

**Setup cell:**

1. Mount Google Drive; set `output_dir` in the config to a Drive folder for checkpoints, metrics and sample dumps.
2. `pip install` the reoptimizer from GitHub, then this repo (`pip install -e .`), plus `ortools`, `transformers`, `peft`, `trl` with pinned versions.
3. Load the cached instances (with `score_before` and `score_opt`) from Drive, so the CP-SAT optimum is computed once, not per session.

**Per-tier runtime:**

| Tier | Colab runtime | Settings |
| --- | --- | --- |
| `smoke` | CPU is enough | Mock policy, no training |
| `tiny` | Free T4 (16 GB) | 0.5B + LoRA, fp16 (T4 has no bf16), group size 4, prompt ≤ \~1k tokens, completion ≤ \~128 tokens, small batch + gradient accumulation |
| `real` | Colab Pro: L4 (24 GB) or A100 | 1.5B–3B + LoRA, bf16, larger groups; optionally vLLM for faster generation |

**Colab-specific requirements:**

- **Resumable runs:** save a checkpoint plus trainer state every N steps to Drive; `run.py` resumes from the latest one, since sessions disconnect.
- **Config-driven device and precision:** `device` and `dtype` live in the config, not the code, so the same code runs on CPU, T4 and A100.
- **Small first runs:** cap steps in `tiny.yaml` so one run finishes well inside a session.
- **A Colab notebook in the repo** (`notebooks/colab_run.ipynb`) that does the setup cell and runs `smoke`, then `tiny`, with one click.

## Repo layout

Use a new repo that installs the reoptimizer as a dependency (`uv add git+https://github.com/7wik/intraday-schedule-reoptimizer`). The solver repo stays clean, and this one is clearly the RL project.

```
rlvr-scheduler/
|-- configs/
|   |-- smoke.yaml
|   |-- tiny.yaml
|   |-- real.yaml
|-- src/rlvr_scheduler/
|   |-- interfaces.py        # the six abstract contracts + Task, Moves, RewardBreakdown
|   |-- registry.py          # name -> implementation, read from config
|   |-- sources/             # instance generators + cache of score_before / score_opt
|   |-- codecs/              # edit_codec.py + tasks/*.yaml schemas
|   |-- rewards/             # tiered.py
|   |-- policies/            # mock.py, hf.py
|   |-- trainers/            # sft.py, grpo.py (thin wrappers over TRL)
|   |-- evaluators/          # basic.py
|   |-- run.py               # `python -m rlvr_scheduler.run configs/smoke.yaml`
|-- tests/                   # codec round-trip, reward tiers, apply() against validator
|-- results/                 # metrics tables + sample dumps (gitignored except final)
|-- README.md
```

Write `interfaces.py` and the tests first. Everything else is filled in behind those contracts.

**Implementation workflow (Claude Code): one sub-agent per component.** The main session holds the design and `interfaces.py`; each component is built by its own sub-agent so the main context stays small.

1. Main session: write `interfaces.py` and the shared test fixtures (a few tiny cached instances) first. These are the contract every sub-agent builds against.
2. One sub-agent per component, in order: `sources` → `codecs` (the generic `EditCodec`) → `rewards` → `policies/mock` → `evaluators` → `run.py` + `smoke.yaml`. Each gets only this doc's section for its component, `interfaces.py`, and the fixtures.
3. Each sub-agent's done criterion: its module plus its tests pass (`pytest tests/test_<component>.py`), with no edits outside its own folder. It returns a short summary, not full file contents.
4. Main session: review each summary and diff, run the whole test suite, then start the next sub-agent.
5. Prompt for every sub-agent ends with: "Do not change interfaces.py; if the contract seems wrong, stop and report."

**Commit after every step.** Once a step's gate check passes, the main session makes one commit for that step, then moves on:

- Message format: `step N: <component> - gate passed` with a one-line summary of what was checked, for example `step 3: EditCodec - round trip reproduces score_opt on 10 instances`.
- Each commit holds only that step's code and tests, so any step can be inspected or reverted on its own.
- Never commit checkpoints, results, `.venv` or secrets (`.gitignore` covers them).
- Push to GitHub after each commit once the remote exists, which also backs up the work before Colab runs.

**Verifying each step yourself.** Don't trust generated code because it runs. Each step has a check that uses your existing, already-tested reoptimizer as ground truth, and you run it yourself before the next step starts.

| Step | Check you run | Passes when |
| --- | --- | --- |
| `interfaces.py` | Read it line by line, about 80 lines; you approve it before any sub-agent starts | Every contract matches this doc |
| Generator + cache | Recompute `score()` and re-solve CP-SAT on 3 cached instances | Cached `score_before` and `score_opt` match exactly; `score_before > score_opt` |
| `EditCodec` | Round trip: CP-SAT answer → edit lines → parse → apply → `validate()` + `score()` | No violations and score equals `score_opt` on every cached instance |
| `EditCodec`, negative cases | Feed hand-written bad lines: unknown id, off-grid time, duplicate move, non-movable activity, missing `END` | Each is rejected with the right error |
| Reward | Four hand-made cases: bad parse, invalid, no-op, optimum | −1.0, −0.5, 0.0 and 1.0 exactly |
| Smoke run | `smoke.yaml` with the mock policy and solver baselines | Table prints and invariants hold: no-op = 0; 0 ≤ hillclimb ≤ 1; CP-SAT = 1.0 on every instance; no policy above 1.0 (that would mean a wrong cached optimum) |
| SFT | Generate on 5 training instances after SFT | Parse rate near 100%; outputs look like CP-SAT's |
| GRPO sanity | Train on a single instance for \~50 steps | Reward rises toward that instance's optimum; if not, the training loop is wrong, not the task |
| Every eval | Read 20 raw completions next to their reward breakdown | Rewards match what you'd score by hand; no reward hacking |

- **You own the tests.** A separate test-writer sub-agent drafts the tests from this doc and your reoptimizer, before the code exists and without seeing it. Expected values come only from your solver, validator and scorer, or from tiny cases worked by hand. You approve each test only if you can say in one sentence why its expected value is right. The implementing sub-agent never edits a test to make it pass. Never derive tests from the finished code: they would just confirm its bugs.
- **Ask for explanations, not just code.** Each sub-agent's summary explains its key decisions in plain words; anything you can't follow, you ask about before merging.
- **A second opinion for the risky parts.** For the codec and the reward, have a separate reviewer sub-agent read the diff against this doc and list mismatches.
- **One gate rule:** no step starts until the previous step's check passes on your machine or Colab.

## Milestones

Each milestone has a finish line. If one slips, cut scope inside it rather than moving the deadline.

### Phase 1 — locked for midnight, end of Dec 7, 2026: smoke runs end to end

- [ ] `interfaces.py` written; the six contracts agreed
- [ ] Generator produces tiny instances; `score_before` and `score_opt` cached for each
- [ ] `EditCodec` codec round-trips: render CP-SAT's answer as text, parse it back, apply it, and `validate()` passes with score = `score_opt`
- [ ] Tiered reward returns the right tier for a hand-made bad parse, an invalid schedule, a no-op and the optimum
- [ ] `smoke` config prints the metrics table for `MockPolicy` and the solver baselines

### By Dec 10, 2026: tiny trains

- [ ] Base 0.5B model's zero-shot row added to the table
- [ ] SFT warm start (\~1 epoch on CP-SAT answers) done; TRL GRPO runs a few hundred steps from both the base model and the SFT checkpoint without crashing
- [ ] Training reward and parse rate rise; no-op rate is tracked
- [ ] 20 sampled completions read by hand to check for reward hacking

### By Dec 11, 2026: shipped

- [ ] Held-out before/after table against the full baseline ladder
- [ ] README: problem, design, results, what failed and why
- [ ] Repo public; link added to your résumé and LinkedIn

**Rules:** two hours stuck on one thing means choose the simplest option and write the question down. No new components until Friday's table exists.

## Later: guardrails and open questions

These come after the smoke tier works. Each is a slot to design in detail next.

**Guardrails:**

- **Reward hacking:** reject duplicate moves of the same activity, moves of non-movable activities, and times outside the shift; sample and read completions at every eval.
- **Output limits:** cap completion length and the number of moves per answer.
- **Safe evaluation:** wrap decode, apply, validate and score in a timeout and try/except so a pathological completion returns a parse error instead of crashing training.
- **Data hygiene:** fixed seeds, held-out instances never seen in training, and a check that no held-out instance duplicates a train one.
- **Reproducibility:** each run saves its config, seed, git commit and metrics together.
- **Training stability:** watch for entropy collapse and all-identical groups (zero advantage); KL is on from the tiny tier; raise β if outputs drift or collapse, and tune it in the `real` tier.

**Open questions:**

- Compute: Google Colab. A free T4 (16 GB) is enough for smoke and tiny with LoRA, group size 4 and short prompts; Colab Pro (L4 or A100) for faster runs and the real tier. Save checkpoints to Drive, since sessions disconnect.
- How small can instances be while still having a real coverage gap to fix?
- Should the prompt include the full staffing curve or only the shortfall intervals? This trades context length against information.
- When to add the disruption term from your `objective/` module to the reward?

**TODO (idea): is there an optimizer "buried" in LLMs?** Can an argument be made like the one in Gruver et al.
(2023), "Large Language Models Are Zero-Shot Time Series Forecasters"? That paper found pretrained LLMs forecast
zero-shot once numbers are encoded well. Here the analogous claim would be that LLMs carry latent MILP-style
optimization ability. Our Phase 1 evidence so far points the other way: zero-shot Qwen 0.5B parses 0% and the
gains appear only after SFT on CP-SAT answers. So the claim needs its own tests before it is made:

- **Zero-shot / few-shot on larger models** (7B–72B or a frontier model) with the same prompts. This is the
  real analogue of the forecasting paper, and an eval only, with no training.
- **"Does it read the numbers?" ablation:** shuffle or replace the staffing curves in the prompt and re-run.
  If the answers barely change, the model is matching the format, not optimizing. This is cheap on existing
  checkpoints, using val only.
- **Staffing-blind baseline:** valid moves chosen without looking at staffing (like `random`). A trained or
  zero-shot model must clearly beat it before "solving" is claimed.
- **Size generalization:** instances bigger than the training ones (more agents and queues). A solver scales
  with size; a memorized pattern breaks.

**Data plan (Phase 2):** develop on generated instances now. Later, add credibility two ways:

- **Publish the generated dataset on Hugging Face,** with instances, CP-SAT optima and the generator seed, so others can reproduce the results.
- **Primary public task: INRC-II with disruptions (decided).** INRC-II is the standard, widely cited nurse-rostering benchmark, with public instances and an official validator. Turn it into re-rostering by adding nurse absences to a solved roster, following Wickert, Smet & Vanden Berghe (2019), "The nurse rerostering problem: strategies for reconstructing disrupted schedules," and cite both. Start with one week of the smallest instances. No published re-rostering costs exist, so compare against the baseline ladder (no-op, hillclimb, CP-SAT optimum). Same `EditCodec` with a `SET` schema.
- **Secondary public test set: nurse re-rostering (NRRP). Not yet cited by others, so it is reported alongside INRC-II, not instead of it.** Veenaas & Buchwitz, HICSS 2026, "Benchmarking the Nurse Re-Rostering Problem." It has the same structure as ours (repair a disrupted schedule, minimize deviation from the original), an open-source generator (NRRPGen) for training instances, and 38 benchmark instances (14- and 28-day, 5–30 nurses) with published per-instance costs to compare against. Needs a new `InstanceSource` + `Codec` + `Reward`, plus a CP-SAT model of its constraints. Its codec keeps the same edit-list idea as MOVE: one line per changed cell, SET \<nurse> \<day> \<EARLY|LATE|NIGHT|OFF>, and every unlisted cell keeps the disturbed roster's value. SCHEDBench was ruled out: test split only, prompts median \~6k tokens, different problems.
- **Ground instances in real demand:** take real contact-center arrival or call-volume data (for example the Technion SEE Lab call-center data or call-volume sets on Kaggle; on Hugging Face, [Kalyvoxai/inbound-call-statistics-2026](https://huggingface.co/datasets/Kalyvoxai/inbound-call-statistics-2026) has timestamped inbound calls across six sectors; check licenses and whether it is synthetic), turn it into the staffing-requirement curves, and keep agents and schedules synthetic. That makes the instances realistic without needing anyone's private rosters.

### Fine-tuning for a public benchmark (Phase 2 settings)

"Fine-tuning on a public benchmark" means: train on instances **generated in that benchmark's format**, then evaluate on the **official public instances**. The official instances are never trained or tuned on; otherwise the results are leaked and unpublishable. The pipeline code stays the same; only the config and three per-task adapters change.

```yaml
# configs/phase2_inrc.yaml  (Phase 1 equivalent: configs/tiny.yaml)
task: nrrp                     # codec schema tasks/nrrp.yaml (SET lines); Phase 1 uses: intraday (MOVE lines)
source:
  name: inrc2_absences         # INRC-II scenarios + generated absences (Wickert et al. 2019 style); alt: nrrp_generated
  train: {n: 500, seed: 1}     # generated, CP-SAT-labeled: used for SFT and GRPO
  val:   {n: 20,  seed: 2}     # generated: checkpoint selection only
  test:  public                # official public instances: evaluation only
reward:
  name: tiered
  reference: optimum           # training: CP-SAT optimum on generated instances; use best_known if CP-SAT times out
eval:
  reference: best_known        # public test: published cost (NRRP) or best of CP-SAT / hillclimb (INRC-II)
policy:  {name: qwen-0.5b, lora_r: 16}
trainer: {name: grpo, group_size: 4, kl_beta: 0.02}
```

| Setting | Phase 1 (intraday) | Phase 2 (public benchmark) |
| --- | --- | --- |
| `task` | `intraday` (MOVE) | `nrrp` (SET) |
| `source.train` | Own generator | Generator in the benchmark's format |
| `source.test` | Frozen `intraday-test-v1` | Official public instances (eval only) |
| `reward.reference` | `optimum` | `optimum`, or `best_known` when CP-SAT times out |
| `eval.reference` | `optimum` | `best_known` (published or best solver result) |

Per-task adapters needed before a Phase 2 run: the `SET` schema, `list_ids`, `apply`, a validator and scorer for the benchmark's constraints, and a CP-SAT model to label training instances.
