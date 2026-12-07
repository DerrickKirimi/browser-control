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

![System diagram](ARCHITECTURE-1.png)

<details><summary>Mermaid source</summary>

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
</details>

The browser and the model run in one Python process ([BrowserGym wrapper](../src/browser_control/local_browsergym.py#L1-L20), [policy loader](../src/browser_control/lfm3.py#L120-L145)). There is no container and no environment server. A seed fixes [[1]](../src/browser_control/local_browsergym.py#L1-L20) [[2]](../src/browser_control/lfm3.py#L120-L145)
the page. The model writes text, never an action object, and the strict parser decides whether that text is an
action. The terminal reward is the page's own score: an episode succeeds when it is done and its native reward is
positive.

## 2. The models

| | LFM3-1.7B (`book-flight`) | LFM3-VL-2B (`click-color`, `click-button-sequence`) | LFM2-350M (`click-test`) |
| --- | --- | --- | --- |
| Revision | `ac2586a3…` | `ba44bd51…` | The click-test loader does not pin a revision ([loader](../src/browser_control/transformers_policy.py#L12-L14)) [[3]](../src/browser_control/transformers_policy.py#L12-L14) |
| Language-model layers | 24: 12 gated short-convolution, 6 full attention, 6 sliding-window attention (window 256) ([config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)) [[4]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | same backbone ([config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)) [[5]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | Not reported because the loader does not pin a model revision |
| Hidden size, FFN size | 2048, 7680 ([config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)) [[4]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | 2048, 7680 ([config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)) [[5]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | — |
| Attention heads, KV heads, head dim | 16, 4, 128 ([config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)) [[4]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | 16, 4, 128 ([config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)) [[5]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | — |
| Vocabulary, maximum context | 128,000; 262,144 ([config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)) [[4]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | 128,000; 128,000 ([config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)) [[5]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | — |
| Vision encoder | — | 14 layers, hidden size 1024, patch size 16 ([config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)); frozen, no LoRA ([policy setup](../src/browser_control/lfm3_vision.py#L113-L149)) [[5]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) [[6]](../src/browser_control/lfm3_vision.py#L113-L149) | — |
| Stored dtype; dtype on the T4 | bfloat16 ([config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)); FP16 base, FP32 LoRA weights [[4]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | same ([config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)) [[5]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | FP32 throughout |
| LoRA | r 32, α 64, dropout 0; 284 trainable tensors, 32,210,944 parameters ([configuration](../scripts/preflight_lfm3_attention.py#L17-L31)) [[7]](../scripts/preflight_lfm3_attention.py#L17-L31) | r 32, α 64, dropout 0, language model only; 284 tensors ([configuration](../scripts/train_lfm3_vision_grpo.py#L123-L126)) [[8]](../scripts/train_lfm3_vision_grpo.py#L123-L126) | r 8, α 16; 164 tensors ([configuration](../src/browser_control/training.py#L32-L42)) [[9]](../src/browser_control/training.py#L32-L42) |
| LoRA targets | `q_proj k_proj v_proj o_proj in_proj out_proj w1 w2 w3` ([configuration](../scripts/preflight_lfm3_attention.py#L17-L31)) [[7]](../scripts/preflight_lfm3_attention.py#L17-L31) | the same, under `language_model` ([configuration](../scripts/train_lfm3_vision_grpo.py#L16-L16)) [[10]](../scripts/train_lfm3_vision_grpo.py#L16-L16) | `q_proj k_proj v_proj out_proj w1 w2 w3` ([target list](../src/browser_control/training.py#L9-L19)) [[11]](../src/browser_control/training.py#L9-L19) |

The T4 has no bfloat16 support ([NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)), so the LFM3 runs load the base in FP16, run the forward pass under FP16 autocast, cast [[12]](https://www.nvidia.com/en-us/data-center/tesla-t4/)
logits to float32 before the log-softmax, and use `GradScaler(init_scale=1.0)`. The default scale of $2^{16}$
overflowed 278 of 284 gradient tensors in the book-flight gradient check ([gradient-check result](lfm3-book-flight.md#L60-L66)). [[13]](lfm3-book-flight.md#L60-L66)

LoRA adds trainable low-rank updates while the base weights stay frozen; the adapter configuration follows the [PEFT LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora). [[14]](https://huggingface.co/docs/peft/en/developer_guides/lora)

## 3. One step, end to end

One turn of `click-button-sequence` ("Click button ONE, then click button TWO"):

1. **Reset.** `VisionBrowserGymEnvironment` ([`src/browser_control/vision_browser.py:105`](../src/browser_control/vision_browser.py#L105)) resets the MiniWoB page with [[15]](../src/browser_control/vision_browser.py#L105)
   the task seed and captures the screenshot at the same step that produces the page state.
2. **Prompt.** `build_vision_messages` ([`src/browser_control/lfm3_vision.py:56`](../src/browser_control/lfm3_vision.py#L56)) builds a system message asking for [[16]](../src/browser_control/lfm3_vision.py#L56)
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

4. **Parse.** `parse_coordinate_click` ([`src/browser_control/vision_browser.py:57`](../src/browser_control/vision_browser.py#L57)) accepts exactly one such call with [[17]](../src/browser_control/vision_browser.py#L57)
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

[`scripts/train_controlled.py`](../scripts/train_controlled.py), reward `ClickTestReward` ([`src/browser_control/rewards.py:63`](../src/browser_control/rewards.py#L63)). The token contract is in [[18]](../scripts/train_controlled.py) [[19]](../src/browser_control/rewards.py#L63)
[grpo-contract.md](grpo-contract.md). [[20]](grpo-contract.md)

| Tensor | Shape | Notes |
| --- | --- | --- |
| Prompt IDs | `[G, P]`, G = 8, P = 137 | One fixed prompt, repeated |
| `completion_ids`, behaviour log-probs, `completion_mask` | `[G, L]`, L ≤ 32 | Padding masked; a completion truncated at 32 tokens is fully masked (`mask_truncated_completions=True`) |
| Rewards | `[G]` | Native success 1, plus partial format credit that decays to 0 by group 40 |
| Advantages | `[G]` | $(r_i - \bar r)/(s + 10^{-4})$, with $s$ the sample standard deviation (`scale_rewards="group"`) |
| Loss | scalar | `loss_type="grpo"`: per-token surrogate, averaged over each completion's unmasked tokens, then over the $G$ completions |

### 4.2 Click-color GRPO (TRL 1.16)

[`scripts/train_lfm3_vision_grpo.py`](../scripts/train_lfm3_vision_grpo.py) with `NativeVisionGRPOTrainer` ([`src/browser_control/vision_trainer.py`](../src/browser_control/vision_trainer.py)). G = 4 [[21]](../scripts/train_lfm3_vision_grpo.py) [[22]](../src/browser_control/vision_trainer.py)
completions per task, processed as 4 microbatches of one completion (`[1, P + L]` with the image tensors), with
gradients accumulated before one AdamW step, following the [TRL v0.16.0 GRPO guide](https://huggingface.co/docs/trl/v0.16.0/grpo_trainer). The rewards are binary, so with group standard-deviation scaling a [[23]](https://huggingface.co/docs/trl/v0.16.0/grpo_trainer)
group with one success gets advantages $(+1.5, -0.5, -0.5, -0.5)$. Callbacks assert that every microbatch is bound to
its sampled row, and that observation positions receive exactly zero gradient.

### 4.3 Click-button-sequence GRPO (custom, episode level)

[`scripts/train_lfm3_vision_sequence_grpo.py`](../scripts/train_lfm3_vision_sequence_grpo.py) with helpers in [`src/browser_control/vision_sequence_grpo.py`](../src/browser_control/vision_sequence_grpo.py). The group-relative objective is described in [DeepSeekMath](https://arxiv.org/abs/2402.03300). TRL's [[24]](../scripts/train_lfm3_vision_sequence_grpo.py) [[25]](../src/browser_control/vision_sequence_grpo.py) [[26]](https://arxiv.org/abs/2402.03300)
rollout interface returns one completion per prompt, but this task has several turns with a new screenshot each, so
the loop is custom.

| Step | Tensor and shape | Code |
| --- | --- | --- |
| Sample G = 4 episodes, each up to 4 turns | text and completion token IDs per turn | `sample_episode`, [`src/browser_control/vision_sequence_grpo.py`](../src/browser_control/vision_sequence_grpo.py#L40) [[27]](../src/browser_control/vision_sequence_grpo.py#L40) |
| Rewards, advantages | `[G]`; $A_i = r_i - \bar r$, with no division by the standard deviation | `group_advantages`, [`src/browser_control/vision_sequence_grpo.py#L64`](../src/browser_control/vision_sequence_grpo.py#L64) [[28]](../src/browser_control/vision_sequence_grpo.py#L64) |
| Training items | every turn of every episode with $A_i \ne 0$; $N_g$ = completion tokens in the group | `training_turns`, [`src/browser_control/vision_sequence_grpo.py#L72`](../src/browser_control/vision_sequence_grpo.py#L72) [[29]](../src/browser_control/vision_sequence_grpo.py#L72) |
| Input per item | `ids`: `[1, P + L]` (re-encoded prompt with image, then the sampled completion) | [`scripts/train_lfm3_vision_sequence_grpo.py`](../scripts/train_lfm3_vision_sequence_grpo.py#L144-L146) [[30]](../scripts/train_lfm3_vision_sequence_grpo.py#L144-L146) |
| Logits | `[1, L + 1, V]` (`logits_to_keep = L + 1`) | [`scripts/train_lfm3_vision_sequence_grpo.py#L150-L151`](../scripts/train_lfm3_vision_sequence_grpo.py#L150-L151) [[31]](../scripts/train_lfm3_vision_sequence_grpo.py#L150-L151) |
| Log-probs | `[L, V]` after dropping the last position; gathered at the completion tokens to `[L]` | [`scripts/train_lfm3_vision_sequence_grpo.py#L152-L153`](../scripts/train_lfm3_vision_sequence_grpo.py#L152-L153) [[32]](../scripts/train_lfm3_vision_sequence_grpo.py#L152-L153) |
| Loss per item | $-A_i \sum_k \log p_\theta(y_k) / N_g$ | [`scripts/train_lfm3_vision_sequence_grpo.py#L154`](../scripts/train_lfm3_vision_sequence_grpo.py#L154) [[33]](../scripts/train_lfm3_vision_sequence_grpo.py#L154) |
| Update | one clipped AdamW step per group with varied rewards; none for uniform groups | `checked_lora_step`, [`src/browser_control/lfm3_optimization.py:14`](../src/browser_control/lfm3_optimization.py#L14) [[34]](../src/browser_control/lfm3_optimization.py#L14) |

The causal alignment is exact: with the prompt at positions $0..P-1$, the kept logits at positions $P-1..P+L-2$
predict the completion tokens $P..P+L-1$. Sampling uses top-p 0.95, while the loss differentiates the untruncated
softmax, so the sampled and differentiated distributions differ slightly.

### 4.4 Supervised fine-tuning

The [Transformers causal language-modeling guide](https://huggingface.co/docs/transformers/tasks/language_modeling) describes the next-token objective used here. The SFT scripts ([`scripts/train_lfm3_vision_sft.py`](../scripts/train_lfm3_vision_sft.py) and the book-flight SFT in [[35]](https://huggingface.co/docs/transformers/tasks/language_modeling) [[36]](../scripts/train_lfm3_vision_sft.py)
[`src/browser_control/book_flight_sft.py`](../src/browser_control/book_flight_sft.py)) give the prompt, earlier calls and observations label `-100`, and supervise [[37]](../src/browser_control/book_flight_sft.py)
only the current call and its EOS. The loss is the mean token cross-entropy per example, averaged over the examples of
an update: 8 per update for the sequence SFT, 4 for the others.

## 5. Where the code is

| Path | Role |
| --- | --- |
| [`src/browser_control/local_browsergym.py`](../src/browser_control/local_browsergym.py), [`src/browser_control/miniwob_assets.py`](../src/browser_control/miniwob_assets.py) [[38]](../src/browser_control/local_browsergym.py) [[39]](../src/browser_control/miniwob_assets.py) | In-process BrowserGym and the locally served MiniWoB pages |
| [`src/browser_control/vision_browser.py`](../src/browser_control/vision_browser.py) [[40]](../src/browser_control/vision_browser.py) | Screenshot observations, the coordinate parser, pixel mapping |
| [`src/browser_control/actions.py`](../src/browser_control/actions.py), [`src/browser_control/prompts.py`](../src/browser_control/prompts.py) [[41]](../src/browser_control/actions.py) [[42]](../src/browser_control/prompts.py) | The text action parser and prompts for `click-test` |
| [`src/browser_control/lfm3.py`](../src/browser_control/lfm3.py), [`src/browser_control/lfm3_vision.py`](../src/browser_control/lfm3_vision.py), [`src/browser_control/transformers_policy.py`](../src/browser_control/transformers_policy.py) [[43]](../src/browser_control/lfm3.py) [[44]](../src/browser_control/lfm3_vision.py) [[45]](../src/browser_control/transformers_policy.py) | Policies: pinned model loading, encoding, seeded generation |
| [`src/browser_control/`](../src/browser_control/) [[46]](../src/browser_control/) | `book-flight` solver, rollout, SFT encoding, evaluation and trace audit |
| [`src/browser_control/rewards.py`](../src/browser_control/rewards.py), [`src/browser_control/training.py`](../src/browser_control/training.py) [[47]](../src/browser_control/rewards.py) [[48]](../src/browser_control/training.py) | `click-test` reward and TRL training |
| [`src/browser_control/vision_trainer.py`](../src/browser_control/vision_trainer.py), [`src/browser_control/vision_rollout.py`](../src/browser_control/vision_rollout.py), [`src/browser_control/lfm3_trainer.py`](../src/browser_control/lfm3_trainer.py) [[22]](../src/browser_control/vision_trainer.py) [[49]](../src/browser_control/vision_rollout.py) [[50]](../src/browser_control/lfm3_trainer.py) | TRL 1.16 subclasses and staged rollouts |
| [`src/browser_control/vision_sequence_grpo.py`](../src/browser_control/vision_sequence_grpo.py), [`src/browser_control/lfm3_optimization.py`](../src/browser_control/lfm3_optimization.py) [[25]](../src/browser_control/vision_sequence_grpo.py) [[51]](../src/browser_control/lfm3_optimization.py) | Episode-level GRPO helpers; the checked optimizer step |
| [`src/browser_control/vision_evaluation.py`](../src/browser_control/vision_evaluation.py), [`src/browser_control/evaluation.py`](../src/browser_control/evaluation.py) [[52]](../src/browser_control/vision_evaluation.py) [[53]](../src/browser_control/evaluation.py) | Evaluation and the reserved-seed lock |
| [`scripts/`](../scripts) [[54]](../scripts) | One entry point per step: expert collection, training, evaluation, contract checks, replays, `verify_reported_numbers.py` |
| [`tests/`](../tests) [[55]](../tests) | CPU tests: parsers, rewards, trainer contracts |

## Compared with the references

DesignWorld treats computer use as rebuilding a target design in one of 14 editors, with mouse-and-keyboard interaction and artifacts graded after completion [[61]](https://huggingface.co/collections/perpetual-research/designworld). This project shares the screenshot/action loop and outcome-based reward, but narrows the task family to MiniWoW browser pages and uses the page's native scorer rather than grading a saved design artifact [[38]](../src/browser_control/local_browsergym.py#L1-L20) [[47]](../src/browser_control/rewards.py#L1-L80).

OpenWebRL studies online multi-turn RL on live websites with scalable browser infrastructure, supervised initialization, multimodal context management and trajectory success judging [[62]](https://arxiv.org/abs/2606.02031). Here the browser stays in-process, tasks run in a local MiniWoB environment, and the current work emphasizes a strict action grammar, locked evaluation seeds and small-model LoRA experiments [[1]](../src/browser_control/local_browsergym.py#L1-L20) [[52]](../src/browser_control/vision_evaluation.py#L1-L120). That smaller scope makes the training/evaluation loop inspectable, while it does not claim OpenWebRL's live-site scale.

Fara1.5-4B is another computer-use reference with a published learning-environment paper [[63]](https://huggingface.co/microsoft/Fara1.5-4B). Its model/task scale and deployment setting differ from the pinned LFM models and deterministic MiniWoB tasks here; this architecture therefore uses it as context, not as a directly comparable benchmark.

## 6. Trust and isolation

- **The model controls only its text.** Every action passes the strict parser; invalid text ends the episode and is
  never repaired.
- **The reward comes from the page.** Success is the MiniWoB scorer's own terminal reward, recomputed from `done` and
  `native_reward` in every report.
- **Only LoRA trains.** Each script checks that every trainable name is a LoRA tensor (and in `language_model` for
  vision), and hashes all frozen parameters before and after training.
- **Held-out seeds are locked.** The evaluator refuses reserved seeds unless a protocol file names the seeds, the
  adapter hashes and the decoder; each report records that file's SHA-256.
- **Numbers are recounted offline.** [`scripts/verify_reported_numbers.py`](../scripts/verify_reported_numbers.py) checks every evidence file against pinned [[56]](../scripts/verify_reported_numbers.py)
  hashes and recounts each published number from the raw episodes.

## Related documents

- [grpo-contract.md](grpo-contract.md): the one-step GRPO token contract. [[20]](grpo-contract.md)
- [vision-grpo.md](vision-grpo.md): the vision GRPO runs. [[57]](vision-grpo.md)
- [lfm3-book-flight.md](lfm3-book-flight.md): `book-flight` methods. [[58]](lfm3-book-flight.md)
- [reproducing.md](reproducing.md) and [evidence-index.md](evidence-index.md): reproducing results and the evidence [[59]](reproducing.md) [[60]](evidence-index.md)
  layout.

## References

1. [BrowserGym wrapper](../src/browser_control/local_browsergym.py#L1-L20)
2. [policy loader](../src/browser_control/lfm3.py#L120-L145)
3. [loader](../src/browser_control/transformers_policy.py#L12-L14)
4. [config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)
5. [config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)
6. [policy setup](../src/browser_control/lfm3_vision.py#L113-L149)
7. [configuration](../scripts/preflight_lfm3_attention.py#L17-L31)
8. [configuration](../scripts/train_lfm3_vision_grpo.py#L123-L126)
9. [configuration](../src/browser_control/training.py#L32-L42)
10. [configuration](../scripts/train_lfm3_vision_grpo.py#L16-L16)
11. [target list](../src/browser_control/training.py#L9-L19)
12. [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
13. [gradient-check result](lfm3-book-flight.md#L60-L66)
14. [PEFT LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora)
15. [src/browser_control/vision_browser.py:105](../src/browser_control/vision_browser.py#L105)
16. [src/browser_control/lfm3_vision.py:56](../src/browser_control/lfm3_vision.py#L56)
17. [src/browser_control/vision_browser.py:57](../src/browser_control/vision_browser.py#L57)
18. [scripts/train_controlled.py](../scripts/train_controlled.py)
19. [src/browser_control/rewards.py:63](../src/browser_control/rewards.py#L63)
20. [grpo-contract.md](grpo-contract.md)
21. [scripts/train_lfm3_vision_grpo.py](../scripts/train_lfm3_vision_grpo.py)
22. [src/browser_control/vision_trainer.py](../src/browser_control/vision_trainer.py)
23. [TRL v0.16.0 GRPO guide](https://huggingface.co/docs/trl/v0.16.0/grpo_trainer)
24. [scripts/train_lfm3_vision_sequence_grpo.py](../scripts/train_lfm3_vision_sequence_grpo.py)
25. [src/browser_control/vision_sequence_grpo.py](../src/browser_control/vision_sequence_grpo.py)
26. [DeepSeekMath](https://arxiv.org/abs/2402.03300)
27. [src/browser_control/vision_sequence_grpo.py](../src/browser_control/vision_sequence_grpo.py#L40)
28. [line 64](../src/browser_control/vision_sequence_grpo.py#L64)
29. [line 72](../src/browser_control/vision_sequence_grpo.py#L72)
30. [scripts/train_lfm3_vision_sequence_grpo.py](../scripts/train_lfm3_vision_sequence_grpo.py#L144-L146)
31. [lines 150–151](../scripts/train_lfm3_vision_sequence_grpo.py#L150-L151)
32. [lines 152–153](../scripts/train_lfm3_vision_sequence_grpo.py#L152-L153)
33. [line 154](../scripts/train_lfm3_vision_sequence_grpo.py#L154)
34. [src/browser_control/lfm3_optimization.py:14](../src/browser_control/lfm3_optimization.py#L14)
35. [Transformers causal language-modeling guide](https://huggingface.co/docs/transformers/tasks/language_modeling)
36. [scripts/train_lfm3_vision_sft.py](../scripts/train_lfm3_vision_sft.py)
37. [src/browser_control/book_flight_sft.py](../src/browser_control/book_flight_sft.py)
38. [src/browser_control/local_browsergym.py](../src/browser_control/local_browsergym.py)
39. [src/browser_control/miniwob_assets.py](../src/browser_control/miniwob_assets.py)
40. [src/browser_control/vision_browser.py](../src/browser_control/vision_browser.py)
41. [src/browser_control/actions.py](../src/browser_control/actions.py)
42. [src/browser_control/prompts.py](../src/browser_control/prompts.py)
43. [src/browser_control/lfm3.py](../src/browser_control/lfm3.py)
44. [src/browser_control/lfm3_vision.py](../src/browser_control/lfm3_vision.py)
45. [src/browser_control/transformers_policy.py](../src/browser_control/transformers_policy.py)
46. [src/browser_control/](../src/browser_control/)
47. [src/browser_control/rewards.py](../src/browser_control/rewards.py)
48. [src/browser_control/training.py](../src/browser_control/training.py)
49. [src/browser_control/vision_rollout.py](../src/browser_control/vision_rollout.py)
50. [src/browser_control/lfm3_trainer.py](../src/browser_control/lfm3_trainer.py)
51. [src/browser_control/lfm3_optimization.py](../src/browser_control/lfm3_optimization.py)
52. [src/browser_control/vision_evaluation.py](../src/browser_control/vision_evaluation.py)
53. [src/browser_control/evaluation.py](../src/browser_control/evaluation.py)
54. [scripts/](../scripts)
55. [tests/](../tests)
56. [scripts/verify_reported_numbers.py](../scripts/verify_reported_numbers.py)
57. [vision-grpo.md](vision-grpo.md)
58. [lfm3-book-flight.md](lfm3-book-flight.md)
59. [reproducing.md](reproducing.md)
60. [evidence-index.md](evidence-index.md)
61. [DesignWorld collection](https://huggingface.co/collections/perpetual-research/designworld)
62. [OpenWebRL paper](https://arxiv.org/abs/2606.02031)
63. [Fara1.5-4B model card](https://huggingface.co/microsoft/Fara1.5-4B)
