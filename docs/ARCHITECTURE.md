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

BrowserGym provides a unified gym-like interface for web-agent environments; MiniWoB++ supplies scripted web-interaction tasks. [[1]](https://arxiv.org/abs/2412.05467) [[2]](https://arxiv.org/abs/1802.08802)

The browser and the model run in one Python process ([BrowserGym wrapper](../src/browser_control/local_browsergym.py#L1-L20), [policy loader](../src/browser_control/lfm3.py#L120-L145)). There is no container and no environment server. A seed fixes [[3]](../src/browser_control/local_browsergym.py#L1-L20) [[4]](../src/browser_control/lfm3.py#L120-L145)
the page. The model writes text, never an action object, and the strict parser decides whether that text is an
action. The terminal reward is the page's own score: an episode succeeds when it is done and its native reward is
positive.

## 2. The models

| | LFM3-1.7B (`book-flight`) | LFM3-VL-2B (`click-color`, `click-button-sequence`) | LFM2-350M (`click-test`) |
| --- | --- | --- | --- |

The LFM3 family is described in Liquid AI's release and technical report; its pinned Hugging Face model cards accompany the pinned configs. [[5]](https://www.liquid.ai/blog/lfm3) [[6]](https://arxiv.org/abs/2612.00514v1) [[7]](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7) [[8]](https://huggingface.co/LiquidAI/LFM3-VL-2B/tree/ba44bd51db20a2753f28c273a1571ccaa210d954)

| Revision | `ac2586a3…` | `ba44bd51…` | The click-test loader does not pin a revision ([loader](../src/browser_control/transformers_policy.py#L12-L14)) [[9]](../src/browser_control/transformers_policy.py#L12-L14) |
| Language-model layers | 24: 12 gated short-convolution, 6 full attention, 6 sliding-window attention (window 256) [[10]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | same backbone [[11]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | Not reported because the loader does not pin a model revision |
| Hidden size, FFN size | 2048, 7680 [[10]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | 2048, 7680 [[11]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | — |
| Attention heads, KV heads, head dim | 16, 4, 128 [[10]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | 16, 4, 128 [[11]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | — |
| Vocabulary, maximum context | 128,000; 262,144 [[10]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | 128,000; 128,000 [[11]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | — |
| Vision encoder | — | 14 layers, hidden size 1024, patch size 16; frozen, no LoRA ([policy setup](../src/browser_control/lfm3_vision.py#L113-L149)) [[11]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) [[12]](../src/browser_control/lfm3_vision.py#L113-L149) | — |
| Stored dtype; dtype on the T4 | bfloat16; FP16 base, FP32 LoRA weights [[10]](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json) | same [[11]](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json) | FP16/BF16 selected by the validated device [[9]](../src/browser_control/transformers_policy.py#L87-L104) |
| LoRA | r 32, α 64, dropout 0; 284 trainable tensors, 32,210,944 parameters [[13]](../scripts/preflight_lfm3_attention.py#L17-L31) | r 32, α 64, dropout 0, language model only; 284 tensors [[14]](../scripts/train_lfm3_vision_grpo.py#L123-L126) | r 8, α 16; 164 tensors [[15]](../src/browser_control/training.py#L32-L42) |
| LoRA targets | `q_proj k_proj v_proj o_proj in_proj out_proj w1 w2 w3` [[13]](../scripts/preflight_lfm3_attention.py#L17-L31) | the same, under `language_model` [[14]](../scripts/train_lfm3_vision_grpo.py#L16-L16) | `q_proj k_proj v_proj out_proj w1 w2 w3` ([target list](../src/browser_control/training.py#L9-L19)) [[15]](../src/browser_control/training.py#L9-L19) |

The T4 has no bfloat16 support (NVIDIA T4 specifications), so the LFM3 runs load the base in FP16, run the forward pass under FP16 autocast, cast [[16]](https://www.nvidia.com/en-us/data-center/tesla-t4/)
logits to float32 before the log-softmax, and use `GradScaler(init_scale=1.0)`. The default scale of $2^{16}$
overflowed 278 of 284 gradient tensors in the book-flight gradient check ([gradient-check result](lfm3-book-flight.md#L60-L66)). [[17]](lfm3-book-flight.md#L60-L66)

LoRA adds trainable low-rank updates while the base weights stay frozen, as introduced by the LoRA paper; the adapter configuration follows the PEFT LoRA guide. [[18]](https://arxiv.org/abs/2106.09685) [[19]](https://huggingface.co/docs/peft/en/developer_guides/lora)

## 3. One step, end to end

One turn of `click-button-sequence` ("Click button ONE, then click button TWO"):

1. **Reset.** `VisionBrowserGymEnvironment` ([`src/browser_control/vision_browser.py:105`](../src/browser_control/vision_browser.py#L105)) resets the MiniWoB page with [[20]](../src/browser_control/vision_browser.py#L105)
   the task seed and captures the screenshot at the same step that produces the page state.
2. **Prompt.** `build_vision_messages` ([`src/browser_control/lfm3_vision.py:56`](../src/browser_control/lfm3_vision.py#L56)) builds a system message asking for [[12]](../src/browser_control/lfm3_vision.py#L56)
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

4. **Parse.** `parse_coordinate_click` ([`src/browser_control/vision_browser.py:57`](../src/browser_control/vision_browser.py#L57)) accepts exactly one such call with [[20]](../src/browser_control/vision_browser.py#L57)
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

[`scripts/train_controlled.py`](../scripts/train_controlled.py#L1-L303), reward `ClickTestReward` ([`src/browser_control/rewards.py:63`](../src/browser_control/rewards.py#L63)). The TRL versioned trainer API is documented by Hugging Face. [[21]](https://huggingface.co/docs/trl/v0.29.0/grpo_trainer) The token contract is in [[22]](../scripts/train_controlled.py#L1-L303) [[23]](../src/browser_control/rewards.py#L63)
[[24]](grpo-contract.md#L1-L51).

| Tensor | Shape | Notes |
| --- | --- | --- |
| Prompt IDs | `[G, P]`, G = 8, P = 137 | One fixed prompt, repeated |
| `completion_ids`, behaviour log-probs, `completion_mask` | `[G, L]`, L ≤ 32 | Padding masked; a completion truncated at 32 tokens is fully masked (`mask_truncated_completions=True`) |
| Rewards | `[G]` | Native success 1, plus partial format credit that decays to 0 by group 40 |
| Advantages | `[G]` | $(r_i - \bar r)/(s + 10^{-4})$, with $s$ the sample standard deviation (`scale_rewards="group"`) |
| Loss | scalar | `loss_type="grpo"`: per-token surrogate, averaged over each completion's unmasked tokens, then over the $G$ completions |

### 4.2 Click-color GRPO (TRL 1.16)

[`scripts/train_lfm3_vision_grpo.py`](../scripts/train_lfm3_vision_grpo.py#L1-L248) with `NativeVisionGRPOTrainer` ([`src/browser_control/vision_trainer.py`](../src/browser_control/vision_trainer.py#L1-L225)). G = 4 [[14]](../scripts/train_lfm3_vision_grpo.py#L1-L248) [[25]](../src/browser_control/vision_trainer.py#L1-L225)
completions per task, processed as 4 microbatches of one completion (`[1, P + L]` with the image tensors), with
gradients accumulated before one AdamW step, following the TRL v0.16.0 GRPO guide. GRPO was introduced in DeepSeekMath. [[26]](https://arxiv.org/abs/2402.03300) The rewards are binary, so with group standard-deviation scaling a [[27]](https://huggingface.co/docs/trl/v0.16.0/grpo_trainer)
group with one success gets advantages $(+1.5, -0.5, -0.5, -0.5)$. Callbacks assert that every microbatch is bound to
its sampled row, and that observation positions receive exactly zero gradient.

### 4.3 Click-button-sequence GRPO (custom, episode level)

The group-relative objective is described in DeepSeekMath [[26]](https://arxiv.org/abs/2402.03300). TRL's v0.16 rollout interface returns one completion per prompt [[27]](https://huggingface.co/docs/trl/v0.16.0/grpo_trainer); this task has several turns with a new screenshot each, so its custom loop is implemented in [`scripts/train_lfm3_vision_sequence_grpo.py`](../scripts/train_lfm3_vision_sequence_grpo.py#L1-L193) [[28]](../scripts/train_lfm3_vision_sequence_grpo.py#L1-L193) and [`src/browser_control/vision_sequence_grpo.py`](../src/browser_control/vision_sequence_grpo.py#L1-L82) [[29]](../src/browser_control/vision_sequence_grpo.py#L1-L82).

| Step | Tensor and shape | Code |
| --- | --- | --- |
| Sample G = 4 episodes, each up to 4 turns | text and completion token IDs per turn | `sample_episode`, [`src/browser_control/vision_sequence_grpo.py`](../src/browser_control/vision_sequence_grpo.py#L40) [[29]](../src/browser_control/vision_sequence_grpo.py#L40) |
| Rewards, advantages | `[G]`; $A_i = r_i - \bar r$, with no division by the standard deviation | `group_advantages`, [`src/browser_control/vision_sequence_grpo.py#L64`](../src/browser_control/vision_sequence_grpo.py#L64) [[29]](../src/browser_control/vision_sequence_grpo.py#L64) |
| Training items | every turn of every episode with $A_i \ne 0$; $N_g$ = completion tokens in the group | `training_turns`, [`src/browser_control/vision_sequence_grpo.py#L72`](../src/browser_control/vision_sequence_grpo.py#L72) [[29]](../src/browser_control/vision_sequence_grpo.py#L72) |
| Input per item | `ids`: `[1, P + L]` (re-encoded prompt with image, then the sampled completion) | [`scripts/train_lfm3_vision_sequence_grpo.py`](../scripts/train_lfm3_vision_sequence_grpo.py#L144-L146) [[28]](../scripts/train_lfm3_vision_sequence_grpo.py#L144-L146) |
| Logits | `[1, L + 1, V]` (`logits_to_keep = L + 1`) | [`scripts/train_lfm3_vision_sequence_grpo.py#L150-L151`](../scripts/train_lfm3_vision_sequence_grpo.py#L150-L151) [[28]](../scripts/train_lfm3_vision_sequence_grpo.py#L150-L151) |
| Log-probs | `[L, V]` after dropping the last position; gathered at the completion tokens to `[L]` | [`scripts/train_lfm3_vision_sequence_grpo.py#L152-L153`](../scripts/train_lfm3_vision_sequence_grpo.py#L152-L153) [[28]](../scripts/train_lfm3_vision_sequence_grpo.py#L152-L153) |
| Loss per item | $-A_i \sum_k \log p_\theta(y_k) / N_g$ | [`scripts/train_lfm3_vision_sequence_grpo.py#L154`](../scripts/train_lfm3_vision_sequence_grpo.py#L154) [[28]](../scripts/train_lfm3_vision_sequence_grpo.py#L154) |
| Update | one clipped AdamW step per group with varied rewards; none for uniform groups | `checked_lora_step`, [`src/browser_control/lfm3_optimization.py:14`](../src/browser_control/lfm3_optimization.py#L14) [[30]](../src/browser_control/lfm3_optimization.py#L14) |

The causal alignment is exact: with the prompt at positions $0..P-1$, the kept logits at positions $P-1..P+L-2$
predict the completion tokens $P..P+L-1$. Sampling uses top-p 0.95, while the loss differentiates the untruncated
softmax, so the sampled and differentiated distributions differ slightly.

### 4.4 Supervised fine-tuning

The Transformers causal language-modeling guide describes the next-token objective used here. The SFT scripts ([`scripts/train_lfm3_vision_sft.py`](../scripts/train_lfm3_vision_sft.py#L1-L180) and the book-flight SFT in [[31]](https://huggingface.co/docs/transformers/tasks/language_modeling) [[32]](../scripts/train_lfm3_vision_sft.py#L1-L180)
[`src/browser_control/book_flight_sft.py`](../src/browser_control/book_flight_sft.py#L1-L78)) give the prompt, earlier calls and observations label `-100`, and supervise [[33]](../src/browser_control/book_flight_sft.py#L1-L78)
only the current call and its EOS. The loss is the mean token cross-entropy per example, averaged over the examples of
an update: 8 per update for the sequence SFT, 4 for the others.

## 5. Where the code is

| Path | Role |
| --- | --- |
| [`src/browser_control/local_browsergym.py`](../src/browser_control/local_browsergym.py#L1-L173), [`src/browser_control/miniwob_assets.py`](../src/browser_control/miniwob_assets.py#L1-L101) [[3]](../src/browser_control/local_browsergym.py#L1-L173) [[34]](../src/browser_control/miniwob_assets.py#L1-L101) | In-process BrowserGym and the locally served MiniWoB pages |
| [`src/browser_control/vision_browser.py`](../src/browser_control/vision_browser.py#L1-L145) [[20]](../src/browser_control/vision_browser.py#L1-L145) | Screenshot observations, the coordinate parser, pixel mapping |
| [`src/browser_control/actions.py`](../src/browser_control/actions.py#L1-L63), [`src/browser_control/prompts.py`](../src/browser_control/prompts.py#L1-L37) [[35]](../src/browser_control/actions.py#L1-L63) [[36]](../src/browser_control/prompts.py#L1-L37) | The text action parser and prompts for `click-test` |
| [`src/browser_control/lfm3.py`](../src/browser_control/lfm3.py#L1-L245), [`src/browser_control/lfm3_vision.py`](../src/browser_control/lfm3_vision.py#L1-L273), [`src/browser_control/transformers_policy.py`](../src/browser_control/transformers_policy.py#L1-L141) [[4]](../src/browser_control/lfm3.py#L1-L245) [[12]](../src/browser_control/lfm3_vision.py#L1-L273) [[9]](../src/browser_control/transformers_policy.py#L1-L141) | Policies: pinned model loading, encoding, seeded generation |
| [`src/browser_control/`](../src/browser_control/) [[37]](../src/browser_control/) | `book-flight` solver, rollout, SFT encoding, evaluation and trace audit |
| [`src/browser_control/rewards.py`](../src/browser_control/rewards.py#L1-L185), [`src/browser_control/training.py`](../src/browser_control/training.py#L1-L164) [[23]](../src/browser_control/rewards.py#L1-L185) [[15]](../src/browser_control/training.py#L1-L164) | `click-test` reward and TRL training |
| [`src/browser_control/vision_trainer.py`](../src/browser_control/vision_trainer.py#L1-L225), [`src/browser_control/vision_rollout.py`](../src/browser_control/vision_rollout.py#L1-L87), [`src/browser_control/lfm3_trainer.py`](../src/browser_control/lfm3_trainer.py#L1-L28) [[25]](../src/browser_control/vision_trainer.py#L1-L225) [[38]](../src/browser_control/vision_rollout.py#L1-L87) [[39]](../src/browser_control/lfm3_trainer.py#L1-L28) | TRL 1.16 subclasses and staged rollouts |
| [`src/browser_control/vision_sequence_grpo.py`](../src/browser_control/vision_sequence_grpo.py#L1-L82), [`src/browser_control/lfm3_optimization.py`](../src/browser_control/lfm3_optimization.py#L1-L48) [[29]](../src/browser_control/vision_sequence_grpo.py#L1-L82) [[30]](../src/browser_control/lfm3_optimization.py#L1-L48) | Episode-level GRPO helpers; the checked optimizer step |
| [`src/browser_control/vision_evaluation.py`](../src/browser_control/vision_evaluation.py#L1-L313), [`src/browser_control/evaluation.py`](../src/browser_control/evaluation.py#L1-L152) [[40]](../src/browser_control/vision_evaluation.py#L1-L313) [[41]](../src/browser_control/evaluation.py#L1-L152) | Evaluation and the reserved-seed lock |
| [`scripts/`](../scripts) [[42]](../scripts) | One entry point per step: expert collection, training, evaluation, contract checks, replays, `verify_reported_numbers.py` |
| [`tests/`](../tests) [[43]](../tests) | CPU tests: parsers, rewards, trainer contracts |

## Compared with the references

DesignWorld treats computer use as rebuilding a target design in one of 14 editors, with mouse-and-keyboard interaction and artifacts graded after completion [[44]](https://huggingface.co/collections/perpetual-research/designworld). This project shares the screenshot/action loop and outcome-based reward, but narrows the task family to MiniWoW browser pages and uses the page's native scorer rather than grading a saved design artifact [[3]](../src/browser_control/local_browsergym.py#L1-L20) [[23]](../src/browser_control/rewards.py#L1-L80).

OpenWebRL studies online multi-turn RL on live websites with scalable browser infrastructure, supervised initialization, multimodal context management and trajectory success judging [[45]](https://arxiv.org/abs/2606.02031). Here the browser stays in-process, tasks run in a local MiniWoB environment, and the current work emphasizes a strict action grammar, locked evaluation seeds and small-model LoRA experiments [[3]](../src/browser_control/local_browsergym.py#L1-L20) [[40]](../src/browser_control/vision_evaluation.py#L1-L120). That smaller scope makes the training/evaluation loop inspectable, while it does not claim OpenWebRL's live-site scale.

Fara1.5-4B is another computer-use reference [[46]](https://huggingface.co/microsoft/Fara1.5-4B); its paper studies scalable learning environments for computer-use agents [[51]](https://arxiv.org/abs/2606.20785). Its model/task scale and deployment setting differ from the pinned LFM models and deterministic MiniWoB tasks here; this architecture therefore uses it as context, not as a directly comparable benchmark.

## 6. Trust and isolation

- **The model controls only its text.** Every action passes the strict parser; invalid text ends the episode and is
  never repaired.
- **The reward comes from the page.** Success is the MiniWoB scorer's own terminal reward, recomputed from `done` and
  `native_reward` in every report.
- **Only LoRA trains.** Each script checks that every trainable name is a LoRA tensor (and in `language_model` for
  vision), and hashes all frozen parameters before and after training.
- **Held-out seeds are locked.** The evaluator refuses reserved seeds unless a protocol file names the seeds, the
  adapter hashes and the decoder; each report records that file's SHA-256.
- **Numbers are recounted offline.** [`scripts/verify_reported_numbers.py`](../scripts/verify_reported_numbers.py#L1-L649) checks every evidence file against pinned [[47]](../scripts/verify_reported_numbers.py#L1-L649)
  hashes and recounts each published number from the raw episodes.

## Related documents

- [grpo-contract.md](grpo-contract.md): the one-step GRPO token contract. [[24]](grpo-contract.md#L1-L51)
- [vision-grpo.md](vision-grpo.md): the vision GRPO runs. [[48]](vision-grpo.md#L1-L96)
- [lfm3-book-flight.md](lfm3-book-flight.md): `book-flight` methods. [[17]](lfm3-book-flight.md#L1-L122)
- [reproducing.md](reproducing.md) and [evidence-index.md](evidence-index.md): reproducing results and the evidence [[49]](reproducing.md#L1-L94) [[50]](evidence-index.md#L1-L60)
  layout.

## References

1. [BrowserGym paper](https://arxiv.org/abs/2412.05467)
2. [MiniWoB++ paper](https://arxiv.org/abs/1802.08802)
3. [BrowserGym wrapper: in-process environment](../src/browser_control/local_browsergym.py)
4. [LFM3 loader: pinned model and processor](../src/browser_control/lfm3.py)
5. [Liquid AI LFM3 release](https://www.liquid.ai/blog/lfm3)
6. [LFM3 technical report](https://arxiv.org/abs/2612.00514v1)
7. [LFM3-1.7B pinned model card](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7)
8. [LFM3-VL-2B pinned model card](https://huggingface.co/LiquidAI/LFM3-VL-2B/tree/ba44bd51db20a2753f28c273a1571ccaa210d954)
9. [Transformers policy loader: unpinned LFM2 revision](../src/browser_control/transformers_policy.py)
10. [LFM3-1.7B pinned config.json](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7/config.json)
11. [LFM3-VL-2B pinned config.json](https://huggingface.co/LiquidAI/LFM3-VL-2B/blob/ba44bd51db20a2753f28c273a1571ccaa210d954/config.json)
12. [lfm3_vision.py: vision encoder freeze setup](../src/browser_control/lfm3_vision.py)
13. [preflight_lfm3_attention.py: text LoRA config](../scripts/preflight_lfm3_attention.py)
14. [train_lfm3_vision_grpo.py: vision LoRA config](../scripts/train_lfm3_vision_grpo.py)
15. [training.py: click-test LoRA config](../src/browser_control/training.py)
16. [NVIDIA T4 specifications](https://www.nvidia.com/en-us/data-center/tesla-t4/)
17. [gradient-check result](lfm3-book-flight.md)
18. [LoRA paper](https://arxiv.org/abs/2106.09685)
19. [PEFT LoRA guide](https://huggingface.co/docs/peft/en/developer_guides/lora)
20. [vision_browser.py: coordinate click parser](../src/browser_control/vision_browser.py)
21. [TRL v0.29.0 GRPO documentation](https://huggingface.co/docs/trl/v0.29.0/grpo_trainer)
22. [train_controlled.py: click-test GRPO training](../scripts/train_controlled.py)
23. [rewards.py: click-test reward](../src/browser_control/rewards.py)
24. [grpo-contract.md: one-step GRPO token contract](grpo-contract.md)
25. [vision_trainer.py: NativeVisionGRPOTrainer](../src/browser_control/vision_trainer.py)
26. [DeepSeekMath GRPO paper](https://arxiv.org/abs/2402.03300)
27. [TRL v0.16.0 GRPO trainer docs](https://huggingface.co/docs/trl/v0.16.0/grpo_trainer)
28. [train_lfm3_vision_sequence_grpo.py: episode GRPO loop](../scripts/train_lfm3_vision_sequence_grpo.py)
29. [vision_sequence_grpo.py: episode sampling and advantages](../src/browser_control/vision_sequence_grpo.py)
30. [lfm3_optimization.py: guarded LoRA update](../src/browser_control/lfm3_optimization.py)
31. [Transformers causal language-modeling docs](https://huggingface.co/docs/transformers/tasks/language_modeling)
32. [train_lfm3_vision_sft.py: vision SFT](../scripts/train_lfm3_vision_sft.py)
33. [book_flight_sft.py: book-flight SFT labels](../src/browser_control/book_flight_sft.py)
34. [miniwob_assets.py: local MiniWoB assets](../src/browser_control/miniwob_assets.py)
35. [actions.py: strict text-action parser](../src/browser_control/actions.py)
36. [prompts.py: click-test prompts](../src/browser_control/prompts.py)
37. [browser_control package source](../src/browser_control/)
38. [vision_rollout.py: staged vision rollouts](../src/browser_control/vision_rollout.py)
39. [lfm3_trainer.py: book-flight GRPO trainer](../src/browser_control/lfm3_trainer.py)
40. [vision_evaluation.py: vision evaluation and locked seeds](../src/browser_control/vision_evaluation.py)
41. [evaluation.py: text-policy evaluation](../src/browser_control/evaluation.py)
42. [Training and evaluation scripts](../scripts)
43. [CPU test suite](../tests)
44. [DesignWorld collection](https://huggingface.co/collections/perpetual-research/designworld)
45. [OpenWebRL paper](https://arxiv.org/abs/2606.02031)
46. [Fara1.5-4B model card](https://huggingface.co/microsoft/Fara1.5-4B)
47. [verify_reported_numbers.py: offline result verifier](../scripts/verify_reported_numbers.py)
48. [vision-grpo.md: vision GRPO results](vision-grpo.md)
49. [reproducing.md: reproduction procedures](reproducing.md)
50. [evidence-index.md: evidence inventory](evidence-index.md)
51. [Fara1.5: scalable learning-environments paper](https://arxiv.org/abs/2606.20785)
