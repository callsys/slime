# Nesterov Policy Optimization (NPO)

[[Paper](https://arxiv.org/abs/2612.41057)] [[Docs](../../docs/en/advanced/npo.md)] [[Official Reproduction & Logs](https://github.com/callsys/NPO)]

End-to-end fully-async off-policy RL recipe for **Nesterov Policy Optimization (NPO)** on
`Qwen3-4B-Instruct-2507` with `dapo-math-17k` using slime's Megatron backend and SGLang rollout.

## Quick Start

```bash
bash examples/npo/run-qwen3-4B-npo-fully_async.sh
```

> **Note:** Requires an SGLang image built with `docker/patch/latest/sglang-top_p.patch` for binary
> top-k logprob transport. For the paper's full baseline comparison suite (including the
> general-text perplexity monitor and simulated W4A16 rollout ablation), see
> [`callsys/NPO`](https://github.com/callsys/NPO).
