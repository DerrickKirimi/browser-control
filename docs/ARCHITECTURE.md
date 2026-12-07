# Architecture

How the experiments in this repository are built: the system and its data flow, the three models, one step traced end
to end, the tensors in each training loop, where the code is, and what each component trusts. Line references are to
this commit of the repository. Model figures come from each model's pinned `config.json`. The few figures that are
inferred are marked as such.

## Contents

- [1. The system in one diagram](#1-the-system-in-one-diagram)
- [2. The models](#2-the-models)
- [3. One step, end to end](#3-one-step-end-to-end)
- [4. Training tensors](#4-training-tensors)
  - [4.1 Click-test GRPO (TRL 0.29)](#41-click-test-grpo-trl-029)
  - [4.2 Click-color GRPO (TRL 1.16)](#42-click-color-grpo-trl-116)
  - [4.3 Click-button-sequence GRPO (custom, episode level)](#43-click-button-sequence-grpo-custom-episode-level)
  - [4.4 Supervised fine-tuning](#44-supervised-fine-tuning)
- [5. Where the code is](#5-where-the-code-is)
- [6. Trust and isolation](#6-trust-and-isolation)
- [Related documents](#related-documents)

## 1. The system in one diagram

```mermaid
flowchart LR
    seed["Task seed z"] --> env["MiniWoB++ page in Chromium<br/>(BrowserGym, in the training process)"]
    env -->|"accessibility tree or screenshot"| obs["Observation + goal<br/>(+ earlier clicks)"]
    obs --> tmpl["Chat template<br/>(tools or image tokens)"]
    tmpl --> policy["LFM base model, frozen<br/>+ LoRA adapter"]
    policy -->|"sampled or greedy text"| parser{"Strict parser"}
    parser -->|"invalid"| fail["Episode ends, reward 0"]
    parser -->|"action"| env
    env -->|"done, native reward"| record["Episode record<br/>(text, token IDs, reward)"]
    record --> trainer["Trainer: SFT, TRL GRPO,<br/>or custom episode GRPO"]
    trainer -->|"LoRA update"| policy
    policy --> evaluator["Evaluator<br/>(locked seeds and protocol)"]
    evaluator --> report["Report JSON + hashes"]
    report --> verifier["Offline verifier<br/>(recounts every number)"]
```

The browser and the model run in one Python process. There is no container and no environment server. A seed fixes
the page. The model writes text, never an action object, and the strict parser decides whether that text is an
action. The terminal reward is the page's own score: an episode succeeds when it is done and its native reward is
positive.

## 2. The models

| | LFM3-1.7B (`book-flight`) | LFM3-VL-2B (`click-color`, `click-button-sequence`) | LFM2-350M (`click-test`) |
| --- | --- | --- | --- |
| Revision | `ac2586a3` | `ba44bd51` (`src/browser_control/lfm3_vision.py:18-19`) | recorded per run report |
| Language-model layers | 24: 12 gated short-convolution, 6 full attention, 6 sliding-window attention (window 256) | same backbone | 16, of which 6 attention [inferred from the run report's LoRA target counts] |
| Hidden size, FFN size | 2048, 7680 | 2048, 7680 | — |
| Attention heads, KV heads, head dim | 16, 4, 128 | 16, 4, 128 | — |
| Vocabulary, maximum context | 128,000; 262,144 | 128,000; 128,000 | — |
| Vision encoder | — | 14 layers, hidden size 1024, patch size 16; frozen, no LoRA | — |
| Stored dtype; dtype on the T4 | bfloat16; FP16 base, FP32 LoRA weights | same | FP32 throughout |
| LoRA | r 32, α 64, dropout 0; 284 trainable tensors, 32,210,944 parameters | r 32, α 64, dropout 0, language model only; 284 tensors | r 8, α 16; 164 tensors |
| LoRA targets | `q_proj k_proj v_proj o_proj in_proj out_proj w1 w2 w3` | the same, under `language_model` (`scripts/train_lfm3_vision_grpo.py:16`) | `q_proj k_proj v_proj out_proj w1 w2 w3` |

The T4 has no bfloat16 support, so the LFM3 runs load the base in FP16, run the forward pass under FP16 autocast, cast
logits to float32 before the log-softmax, and use `GradScaler(init_scale=1.0)`. The default scale of $2^{16}$
overflowed 278 of 284 gradient tensors in the book-flight gradient check.

## 3. One step, end to end

One turn of `click-button-sequence` ("Click button ONE, then click button TWO"):

1. **Reset.** `VisionBrowserGymEnvironment` (`src/browser_control/vision_browser.py:105`) resets the MiniWoB page with
   the task seed and captures the screenshot at the same step that produces the page state.
2. **Prompt.** `build_vision_messages` (`src/browser_control/lfm3_vision.py:56`) builds a system message asking for
   exactly one tool call, with integer coordinates from 0 to 1000 spanning the screenshot and no prose. The user
   message is the screenshot and the goal. After the first turn the goal carries the earlier clicks as text. For the
   498×321 MiniWoB frame, the processor produces 160 image tokens in a 335-token prompt.
3. **Generate.** The policy samples at temperature 1 and top-p 0.95, up to 128 tokens, with a recorded generation
   seed. A valid answer is one 23-token call:

   ```text
   <tool_call>
   <function=click>
   <parameter=x>
   172
   </parameter>
   <parameter=y>
   523
   </parameter>
   </function>
   </tool_call>
   ```

4. **Parse.** `parse_coordinate_click` (`src/browser_control/vision_browser.py:57`) accepts exactly one such call with
   integer `x` and `y` in [0, 1000] and nothing else. Anything else ends the episode with reward 0. Nothing is
   repaired or retried.
5. **Act.** `CoordinateClick.render` (`:48`) maps the grid to pixels, $x_{px} = \mathrm{round}(x(W-1)/1000)$, and
   BrowserGym executes a mouse click.
6. **Reward.** The episode ends when the page reports done, or after four turns. Success is
   `done and native_reward > 0`. The record keeps every turn's text, completion token IDs and validity.

## 4. Training tensors

Notation: $G$ is the group size, $P$ the prompt length, $L$ a completion length, $V$ the vocabulary size (128,000 for
LFM3). In every GRPO run here, each sampled batch is used for exactly one optimizer step and the KL coefficient is 0.
The PPO ratio is therefore 1 and the clip is inactive.

### 4.1 Click-test GRPO (TRL 0.29)

`scripts/train_controlled.py`, reward `ClickTestReward` (`src/browser_control/rewards.py:63`). The token contract is in
[grpo-contract.md](grpo-contract.md).

| Tensor | Shape | Notes |
| --- | --- | --- |
| Prompt IDs | `[G, P]`, G = 8, P = 137 | One fixed prompt, repeated |
| `completion_ids`, behaviour log-probs, `completion_mask` | `[G, L]`, L ≤ 32 | Padding masked; a completion truncated at 32 tokens is fully masked (`mask_truncated_completions=True`) |
| Rewards | `[G]` | Native success 1, plus partial format credit that decays to 0 by group 40 |
| Advantages | `[G]` | $(r_i - \bar r)/(s + 10^{-4})$, with $s$ the sample standard deviation (`scale_rewards="group"`) |
| Loss | scalar | `loss_type="grpo"`: per-token surrogate, averaged over each completion's unmasked tokens, then over the $G$ completions |

### 4.2 Click-color GRPO (TRL 1.16)

`scripts/train_lfm3_vision_grpo.py` with `NativeVisionGRPOTrainer` (`src/browser_control/vision_trainer.py`). G = 4
completions per task, processed as 4 microbatches of one completion (`[1, P + L]` with the image tensors), with
gradients accumulated before one AdamW step. The rewards are binary, so with group standard-deviation scaling a
group with one success gets advantages $(+1.5, -0.5, -0.5, -0.5)$. Callbacks assert that every microbatch is bound to
its sampled row, and that observation positions receive exactly zero gradient.

### 4.3 Click-button-sequence GRPO (custom, episode level)

`scripts/train_lfm3_vision_sequence_grpo.py` with helpers in `src/browser_control/vision_sequence_grpo.py`. TRL's
rollout interface returns one completion per prompt, but this task has several turns with a new screenshot each, so
the loop is custom.

| Step | Tensor and shape | Code |
| --- | --- | --- |
| Sample G = 4 episodes, each up to 4 turns | text and completion token IDs per turn | `sample_episode`, `vision_sequence_grpo.py:40` |
| Rewards, advantages | `[G]`; $A_i = r_i - \bar r$, with no division by the standard deviation | `group_advantages`, `:64` |
| Training items | every turn of every episode with $A_i \ne 0$; $N_g$ = completion tokens in the group | `training_turns`, `:72` |
| Input per item | `ids`: `[1, P + L]` (re-encoded prompt with image, then the sampled completion) | `train_lfm3_vision_sequence_grpo.py:144-146` |
| Logits | `[1, L + 1, V]` (`logits_to_keep = L + 1`) | `:150-151` |
| Log-probs | `[L, V]` after dropping the last position; gathered at the completion tokens to `[L]` | `:152-153` |
| Loss per item | $-A_i \sum_k \log p_\theta(y_k) / N_g$ | `:154` |
| Update | one clipped AdamW step per group with varied rewards; none for uniform groups | `checked_lora_step`, `src/browser_control/lfm3_optimization.py:14` |

The causal alignment is exact: with the prompt at positions $0..P-1$, the kept logits at positions $P-1..P+L-2$
predict the completion tokens $P..P+L-1$. Sampling uses top-p 0.95, while the loss differentiates the untruncated
softmax, so the sampled and differentiated distributions differ slightly.

### 4.4 Supervised fine-tuning

The SFT scripts (`scripts/train_lfm3_vision_sft.py` and the book-flight SFT in
`src/browser_control/book_flight_sft.py`) give the prompt, earlier calls and observations label `-100`, and supervise
only the current call and its EOS. The loss is the mean token cross-entropy per example, averaged over the examples of
an update: 8 per update for the sequence SFT, 4 for the others.

## 5. Where the code is

| Path | Role |
| --- | --- |
| `src/browser_control/local_browsergym.py`, `miniwob_assets.py` | In-process BrowserGym and the locally served MiniWoB pages |
| `src/browser_control/vision_browser.py` | Screenshot observations, the coordinate parser, pixel mapping |
| `src/browser_control/actions.py`, `prompts.py` | The text action parser and prompts for `click-test` |
| `src/browser_control/lfm3.py`, `lfm3_vision.py`, `transformers_policy.py` | Policies: pinned model loading, encoding, seeded generation |
| `src/browser_control/book_flight_*.py` | `book-flight` solver, rollout, SFT encoding, evaluation and trace audit |
| `src/browser_control/rewards.py`, `training.py` | `click-test` reward and TRL training |
| `src/browser_control/vision_trainer.py`, `vision_rollout.py`, `lfm3_trainer.py` | TRL 1.16 subclasses and staged rollouts |
| `src/browser_control/vision_sequence_grpo.py`, `lfm3_optimization.py` | Episode-level GRPO helpers; the checked optimizer step |
| `src/browser_control/vision_evaluation.py`, `evaluation.py` | Evaluation and the reserved-seed lock |
| `scripts/` | One entry point per step: expert collection, training, evaluation, contract checks, replays, `verify_reported_numbers.py` |
| `tests/` | CPU tests: parsers, rewards, trainer contracts |

## 6. Trust and isolation

- **The model controls only its text.** Every action passes the strict parser; invalid text ends the episode and is
  never repaired.
- **The reward comes from the page.** Success is the MiniWoB scorer's own terminal reward, recomputed from `done` and
  `native_reward` in every report.
- **Only LoRA trains.** Each script checks that every trainable name is a LoRA tensor (and in `language_model` for
  vision), and hashes all frozen parameters before and after training.
- **Held-out seeds are locked.** The evaluator refuses reserved seeds unless a protocol file names the seeds, the
  adapter hashes and the decoder; each report records that file's SHA-256.
- **Numbers are recounted offline.** `scripts/verify_reported_numbers.py` checks every evidence file against pinned
  hashes and recounts each published number from the raw episodes.

## Related documents

- [grpo-contract.md](grpo-contract.md): the one-step GRPO token contract.
- [vision-grpo.md](vision-grpo.md): the vision GRPO runs.
- [lfm3-book-flight.md](lfm3-book-flight.md): `book-flight` methods.
- [reproducing.md](reproducing.md) and [evidence-index.md](evidence-index.md): reproducing results and the evidence
  layout.
