# Nesterov Policy Optimization (NPO)

[[Paper](https://arxiv.org/abs/2612.41057)] [[Official Reproduction & Logs](https://github.com/callsys/NPO)]

**Nesterov Policy Optimization (NPO)** ([Zhao et al., 2026](https://arxiv.org/abs/2612.41057)) is an
off-policy RL algorithm derived from Policy Mirror Descent with a Nesterov-updated anchor policy.
The anchor combines slow parameter averaging (to damp short-term drift) with lookahead (to track the
current policy). By regularizing updates toward this moving anchor, NPO's ratio-free mirror-descent
objective stabilizes learning from stale, mismatched rollouts—preventing collapse, improving task
accuracy over strong off-policy baselines, and keeping general-text perplexity close to the base
model.

## Method

<p align="center">
  <img src="https://raw.githubusercontent.com/callsys/NPO/main/assets/npo_teaser.png" alt="NPO overview: moving Nesterov anchor and Countdown trajectory" width="80%">
</p>

*Figure 1 from [Zhao et al. (2026)](https://arxiv.org/abs/2612.41057) — Advancing task-specific
capability without forgetting. **(Left)** Unanchored RL drifts into high-perplexity regions and
misses the high-reward optimum, while a frozen anchor limits task progress; NPO tethers updates to a
moving Nesterov anchor to suppress spurious drift while reaching high-reward policies close to
$\pi_0$. **(Right)** Training trajectories on Countdown: NPO climbs to high Pass@1 while staying
close to base-model perplexity, whereas every baseline peaks early and drifts toward higher
perplexity.*

For a response token $a$ sampled from the rollout policy $\mu$, with current policy $\pi_{\theta}$,
anchor $\pi_{\phi}$, and response advantage $A$:

$$
h = \log\frac{\pi_{\theta}(a)}{\pi_{\phi}(a)} + \mathrm{KL}(\mu \,\|\, \pi_{\theta}) - \mathrm{KL}(\mu \,\|\, \pi_{\phi}),
\qquad
L_{\mathrm{NPO}} = \mathrm{mean}_{\text{tokens}}\Big[-A\,h + \frac{1}{2}\,\mathrm{Var}_{v \sim \mu}\big[\log\frac{\pi_{\theta}(v)}{\pi_{\phi}(v)}\big]\Big].
$$

- **$h$** centres the policy-to-anchor log-ratio under the sampler: when the recorded head covers
  the sampler's support, $\mathbb{E}_{a \sim \mu}[h] = 0$ exactly (and with a truncated top-k head,
  the tail bucket approximates this centring), suppressing zero-advantage drift from
  training-inference mismatch.
- The variance term $\frac{1}{2}\mathrm{Var}_{v \sim \mu}[\cdot]$ regularizes the policy toward the anchor on the
  sampler's support and vanishes when $\pi_{\theta} = \pi_{\phi}$. Both KL and variance are evaluated
  in FP64 on the sampler's top-k tokens plus one tail bucket (`--npo-top-k`, reusing slime's binary
  top-k SGLang capture from [score centering](policy-mismatch.md)).

After every finite optimizer step of $\theta$, a CPU FP32 slow average $m$ is updated and combined
with $\theta$ to form the lookahead anchor $\phi$ (evaluated through the actor's own Megatron
forward pass via temporary weight swap, with zero extra GPU-resident model memory):

$$
m \leftarrow \beta\,m + (1-\beta)\,\theta, \qquad \phi \leftarrow \alpha\,\theta + (1-\alpha)\,m .
$$

Default hyperparameters: `--npo-beta 0.99` ($\beta$), `--npo-alpha 0.9` ($\alpha$), and
`--npo-top-k 128`.

## Usage & Recipe

Add these flags to a Megatron RL launch (with `--calculate-per-token-loss`, no KL/entropy penalty,
no TIS, and `--rollout-top-p 1.0`):

```bash
--use-npo \
--npo-beta 0.99 \
--npo-alpha 0.9 \
--npo-top-k 128 \
--calculate-per-token-loss \
--kl-coef 0.0 \
--kl-loss-coef 0.0 \
--entropy-coef 0.0
```

An end-to-end fully-async math reasoning recipe is provided in
`examples/npo/run-qwen3-4B-npo-fully_async.sh`:

```bash
bash examples/npo/run-qwen3-4B-npo-fully_async.sh
```

Logged metrics: `train/npo_var` (variance regularizer), `train/npo_kl` ($\mathrm{KL}(\mu \,\|\, \pi_{\theta})$),
`train/npo_anchor_kl` ($\mathrm{KL}(\mu \,\|\, \pi_{\phi})$), `train/npo_log_ratio`, and `train/npo_log_ratio_abs`.

> **Note:** Like score centering, `--use-npo` requires an SGLang image built with
> `docker/patch/latest/sglang-top_p.patch` for binary top-k logprob transport. The slow average
> shards are saved alongside each Megatron checkpoint as `npo_slow_rank_<rank>.pt` and restored
> automatically on resume.

## Results

<p align="center">
  <img src="https://raw.githubusercontent.com/callsys/NPO/main/assets/npo_training_dynamics.png" alt="NPO training dynamics on Countdown, Math (AIME), and Agentic RL" width="80%">
</p>

*Figure 2 from [Zhao et al. (2026)](https://arxiv.org/abs/2612.41057): training dynamics on
`Qwen3.6-35B-A3B` under asynchronous RL with FP4-quantized rollouts across Countdown, Math
(AIME 24–26), and Agentic RL. **(a–c)** Task performance (Pass@1 / mean success), **(d–f)**
general-text perplexity (base model PPL $\approx 6.46$), and **(g–i)** actor gradient norm versus
policy updates. NPO steadily climbs to the highest task accuracy while keeping general-text
perplexity near the base model and gradient norms stable, whereas unanchored baselines peak early
and degrade.*

## Citation

```bibtex
@article{zhao2026nesterov,
  title={Nesterov Policy Optimization},
  author={Zhao, Yuzhong and Jiang, Lingjie and Jia, Yilin and Wu, Xun and Cheng, Daixuan and Lv, Tengchao and Peng, Zhiliang and Huang, Shaohan and Dong, Li and Cui, Lei and others},
  journal={arXiv preprint arXiv:2612.41057},
  year={2026}
}
```
