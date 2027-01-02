"""Nesterov Policy Optimization (NPO), arXiv:2612.41057.

Per response token, with sampler ``mu``, policy ``pi`` and anchor ``phi``:

    h    = log(pi / phi)(a) + KL(mu || pi) - KL(mu || phi)
    loss = -A * h + Var_{v ~ mu}[log(pi / phi)(v)] / 2            (mean over response tokens)

The KL terms and the variance are taken on the sampler's recorded partition of the vocabulary: its
top-k tokens (``--npo-top-k``) plus one bucket for the rest. A slow FP32 average ``m`` of the local
parameter shards is kept on CPU and updated after every finite optimizer step of ``theta``; before
each batch's anchor forward, the actor's weights are temporarily swapped to the Nesterov lookahead
anchor ``phi`` so policy and anchor run through the exact same forward path:

    m   <- beta * m + (1 - beta) * theta
    phi <- alpha * theta + (1 - alpha) * m

Select it with ``--use-npo``; see docs/en/advanced/npo.md.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

# Rows per chunk of the full-vocabulary workspace; it is recomputed in backward instead of stored.
CHUNK_SIZE = 256

_ParamIter = Callable[[], Iterable[tuple[str, torch.Tensor]]]


def _iter_params(policy: torch.nn.Module | Iterable[torch.nn.Module] | _ParamIter) -> Iterable[tuple[str, torch.Tensor]]:
    """Yield ``(name, tensor)`` pairs from a module, a sequence of modules, or a source callable."""
    if callable(policy) and not isinstance(policy, torch.nn.Module):
        yield from policy()
    elif isinstance(policy, torch.nn.Module):
        yield from policy.named_parameters()
    else:
        for idx, module in enumerate(policy):
            for name, param in module.named_parameters():
                yield f"chunk_{idx}.{name}", param


def _local_shard(param: torch.Tensor) -> torch.Tensor:
    """Local tensor backing ``param`` (the rank's shard for DTensor, or ``param.data``)."""
    data = param.data
    return getattr(data, "_local_tensor", data)


def _gather_errors(error: str | None) -> list[str]:
    if dist.is_available() and dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        return [err for err in errors if err is not None]
    return [error] if error is not None else []


@torch.no_grad()
def init_slow_average(policy: torch.nn.Module | Iterable[torch.nn.Module] | _ParamIter) -> dict[str, torch.Tensor]:
    """Snapshot the initial policy shards into CPU FP32 as ``m_0 = theta_0``."""
    return {
        name: _local_shard(param).detach().to(device="cpu", dtype=torch.float32, copy=True)
        for name, param in _iter_params(policy)
    }


@torch.no_grad()
def update_slow_average(
    policy: torch.nn.Module | Iterable[torch.nn.Module] | _ParamIter,
    slow: dict[str, torch.Tensor],
    beta: float,
) -> None:
    """Advance the CPU FP32 slow average ``m <- beta * m + (1 - beta) * theta`` after an optimizer step."""
    for name, param in _iter_params(policy):
        theta = _local_shard(param).detach().to(device="cpu", dtype=torch.float32)
        if name not in slow:
            slow[name] = theta.clone()
        slow[name].mul_(beta).add_(theta, alpha=1.0 - beta)


def save_slow_average(slow: dict[str, torch.Tensor], local_path: str, rank: int) -> None:
    """Atomically write every rank's FP32 slow-average shard; abort cleanly without partial overwrites."""
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    tmp_path = f"{path}.tmp"
    error = None
    try:
        os.makedirs(local_path, exist_ok=True)
        torch.save(slow, tmp_path)
    except Exception as exc:
        error = f"rank {rank}: {type(exc).__name__}: {exc}"
    failed = _gather_errors(error)
    if failed:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError("Failed to save NPO slow average: " + "; ".join(failed))
    replace_error = None
    try:
        os.replace(tmp_path, path)
    except Exception as exc:
        replace_error = f"rank {rank}: {type(exc).__name__}: {exc}"
    replace_failed = _gather_errors(replace_error)
    if replace_failed:
        raise RuntimeError("Failed to publish NPO slow average: " + "; ".join(replace_failed))


def load_slow_average(
    policy: torch.nn.Module | Iterable[torch.nn.Module] | _ParamIter,
    local_path: str,
    rank: int,
) -> dict[str, torch.Tensor] | None:
    """Load and validate this rank's slow-average shard, or return None if every rank lacks one.

    Raises RuntimeError on partial presence (some ranks missing a shard) or key/shape/dtype mismatch.
    """
    path = os.path.join(local_path, f"npo_slow_rank_{rank}.pt")
    exists = os.path.exists(path)
    if dist.is_available() and dist.is_initialized():
        flags = [None] * dist.get_world_size()
        dist.all_gather_object(flags, exists)
        if any(flags) and not all(flags):
            missing = [r for r, ok in enumerate(flags) if not ok]
            raise RuntimeError(f"Incomplete NPO slow-average checkpoint in {local_path!r}: missing ranks {missing}.")
    if not exists:
        return None
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    expected = {name: _local_shard(param).shape for name, param in _iter_params(policy)}
    if not isinstance(loaded, dict) or set(loaded.keys()) != set(expected.keys()):
        raise RuntimeError(f"NPO slow-average keys in {path!r} do not match the policy parameters.")
    for name, shape in expected.items():
        tensor = loaded[name]
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.shape != shape:
            raise RuntimeError(
                f"NPO slow-average mismatch for {name} in {path!r}: "
                f"expected FP32 {shape}, got {getattr(tensor, 'dtype', type(tensor))} {getattr(tensor, 'shape', None)}."
            )
    return loaded


@contextmanager
def anchor_weights(
    policy: torch.nn.Module | Iterable[torch.nn.Module] | _ParamIter,
    slow: dict[str, torch.Tensor],
    alpha: float,
):
    """Temporarily replace ``policy``'s local shards with ``phi = alpha * theta + (1 - alpha) * m``."""
    saved: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, param in _iter_params(policy):
                if name not in slow:
                    continue
                local = _local_shard(param)
                if local.shape != slow[name].shape:
                    raise RuntimeError(
                        f"NPO anchor shard shape mismatch on {name}: expected {slow[name].shape}, got {local.shape}."
                    )
                saved[name] = local.detach().to(device="cpu", copy=True)
                theta_fp32 = saved[name].to(dtype=torch.float32)
                phi = slow[name].mul(1.0 - alpha).add(theta_fp32, alpha=alpha)
                local.copy_(phi.to(dtype=local.dtype))
        yield
    finally:
        with torch.no_grad():
            for name, param in _iter_params(policy):
                if name in saved:
                    local = _local_shard(param)
                    if local.shape != saved[name].shape:
                        raise RuntimeError(
                            f"NPO restore shape mismatch on {name}: expected {saved[name].shape}, got {local.shape}."
                        )
                    local.copy_(saved[name])


def blend_anchor_stats(
    policy_stats: dict[str, torch.Tensor | list[torch.Tensor]],
    slow_stats: dict[str, torch.Tensor | list[torch.Tensor]],
    alpha: float,
    keys: tuple[str, ...] = (
        "log_probs",
        "kl",
        "head_log_probs",
        "tail_log_prob",
        "npo_anchor_log_probs",
        "npo_anchor_kl",
        "npo_anchor_head_log_probs",
        "npo_anchor_tail_log_prob",
    ),
) -> dict[str, torch.Tensor | list[torch.Tensor]]:
    """Geometric interpolation on the sampler partition ``{top-k, tail}`` in FP64."""
    for key in keys:
        if (key in policy_stats) != (key in slow_stats):
            raise KeyError(f"Asymmetric NPO anchor key {key!r}: policy={key in policy_stats}, slow={key in slow_stats}.")
    out = dict(slow_stats)
    for key in keys:
        if key in policy_stats:
            p_val, s_val = policy_stats[key], slow_stats[key]
            if isinstance(p_val, list) and isinstance(s_val, list):
                out[key] = [
                    (alpha * a.double() + (1.0 - alpha) * b.double()).to(dtype=b.dtype)
                    for a, b in zip(p_val, s_val, strict=True)
                ]
            else:
                out[key] = (alpha * p_val.double() + (1.0 - alpha) * s_val.double()).to(dtype=s_val.dtype)
    return out


def validate_no_dropout(module: torch.nn.Module | Iterable[torch.nn.Module]) -> None:
    """The policy (train mode) and the anchor (eval mode) must be the same function of their weights."""
    modules = [module] if isinstance(module, torch.nn.Module) else list(module)
    for mod in modules:
        for path, child in mod.named_modules():
            if isinstance(child, torch.nn.modules.dropout._DropoutNd) and child.p != 0:
                raise ValueError(f"NPO requires zero dropout: {path}.p={child.p}.")
            for name, value in vars(child).items():  # functional dropout driven by a numeric attribute
                if "dropout" in name and isinstance(value, (float, int)) and value != 0:
                    raise ValueError(f"NPO requires zero dropout: {path}.{name}={value}.")


def validate_npo_args(args) -> None:
    """Validate CLI arguments when ``--use-npo`` is enabled."""
    if not getattr(args, "use_npo", False):
        return
    if getattr(args, "train_backend", "megatron") != "megatron":
        raise ValueError("NPO is supported by the Megatron backend only.")
    if getattr(args, "use_score_centering", False):
        raise ValueError("--use-npo cannot combine with --use-score-centering.")
    beta = getattr(args, "npo_beta", 0.99)
    if not (0.0 < beta < 1.0):
        raise ValueError(f"--npo-beta must be in (0, 1), got {beta}.")
    alpha = getattr(args, "npo_alpha", 0.9)
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"--npo-alpha must be in (0, 1), got {alpha}.")
    anchor_mode = getattr(args, "npo_anchor_mode", "param")
    if anchor_mode not in ("param", "dist"):
        raise ValueError(f"--npo-anchor-mode must be 'param' or 'dist', got {anchor_mode!r}.")
    if getattr(args, "npo_top_k", 128) < 1:
        raise ValueError("--npo-top-k must be positive.")
    if getattr(args, "rollout_top_p", 1.0) != 1.0:
        raise ValueError("--use-npo currently requires --rollout-top-p 1.0 (fixed top-k partition).")
    if getattr(args, "loss_type", "policy_loss") != "policy_loss":
        raise ValueError("--use-npo requires --loss-type policy_loss.")
    if not getattr(args, "calculate_per_token_loss", False):
        raise ValueError("--use-npo requires --calculate-per-token-loss (token-mean loss aggregation).")
    if getattr(args, "use_kl_loss", False) or getattr(args, "kl_loss_coef", 0.0) != 0.0:
        raise ValueError("--use-npo cannot combine with --use-kl-loss or --kl-loss-coef != 0.")
    if getattr(args, "kl_coef", 0.0) != 0.0:
        raise ValueError("--use-npo cannot combine with --kl-coef != 0.")
    if getattr(args, "entropy_coef", 0.0) != 0.0:
        raise ValueError("--use-npo cannot combine with --entropy-coef != 0.")
    for key in (
        "use_tis",
        "use_opd",
        "use_opsm",
        "get_mismatch_metrics",
        "use_unbiased_kl",
        "use_routing_replay",
        "use_rollout_routing_replay",
    ):
        if getattr(args, key, False):
            raise ValueError(f"--use-npo cannot combine with --{key.replace('_', '-')}.")
    if not getattr(args, "compute_advantages_and_returns", True):
        raise ValueError("--use-npo cannot combine with --disable-compute-advantages-and-returns.")
    if getattr(args, "allgather_cp", False) and getattr(args, "context_parallel_size", 1) > 1:
        raise ValueError("--use-npo does not support --allgather-cp with context parallelism.")
    if getattr(args, "custom_pg_loss_reducer_function_path", None):
        raise ValueError("--use-npo does not support a custom PG reducer.")
    if getattr(args, "rollout_logprob_server_url", None):
        raise ValueError(
            "--use-npo requires original sampler probabilities, not a rollout logprob server's recomputation."
        )
    if (
        getattr(args, "custom_generate_function_path", None)
        == "slime.rollout.sglang_streaming_rollout.generate_streaming"
    ):
        raise ValueError("--use-npo does not support streaming rollout.")
    if getattr(args, "advantage_estimator", "grpo") in ("gspo", "cispo"):
        raise ValueError("--use-npo uses a mirror-descent objective; select grpo or a REINFORCE advantage estimator.")
    from slime.utils.score_centering import score_centering_request

    score_centering_request(
        args,
        {
            "temperature": getattr(args, "rollout_temperature", 1.0),
            "top_p": getattr(args, "rollout_top_p", 1.0),
            "top_k": getattr(args, "rollout_top_k", -1),
        },
    )


def _tp_all_reduce(tensor: torch.Tensor, op, tp_group) -> torch.Tensor:
    if tp_group is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(tp_group) > 1:
        dist.all_reduce(tensor, op=op, group=tp_group)
    return tensor


class _AllReduceSumForwardOnly(torch.autograd.Function):
    """Sum across TP ranks in forward, identity in backward (loss is replicated on every TP rank)."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, tp_group) -> torch.Tensor:
        out = tensor.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=tp_group)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


def _tp_differentiable_all_reduce_sum(tensor: torch.Tensor, tp_group) -> torch.Tensor:
    if tp_group is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size(tp_group) > 1:
        return _AllReduceSumForwardOnly.apply(tensor, tp_group)
    return tensor


def _partition_stats(
    logits,
    ids,
    log_mu,
    mu_tail,
    sampled_ids,
    anchor_head=None,
    anchor_tail=None,
    *,
    temperature: float = 1.0,
    tp_group=None,
    vocab_start: int = 0,
    full_vocab: int | None = None,
):
    """Statistics of one chunk of rows on the partition {head tokens, tail bucket} of the sampler.

    The full-vocabulary workspace is FP32 (or wider); the reductions are accumulated in FP64. The
    tail of the model is a logsumexp over its tail logits, so that a small tail is not lost.
    Supports both single-rank (``tp_group=None``) and vocab-parallel Megatron TP logits.
    """
    work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    if temperature != 1.0:
        work = work / temperature

    local_vocab = work.shape[-1]
    total_vocab = local_vocab if full_vocab is None else full_vocab
    vocab_end = vocab_start + local_vocab

    row_max = work.max(-1, keepdim=True).values.detach()
    _tp_all_reduce(row_max, dist.ReduceOp.MAX, tp_group)
    work = work - row_max

    local_sum_exp = work.exp().double().sum(-1)
    total_sum_exp = _tp_differentiable_all_reduce_sum(local_sum_exp, tp_group)
    log_z = total_sum_exp.log()

    local_head_mask = (ids >= vocab_start) & (ids < vocab_end)
    local_head_ids = (ids - vocab_start).clamp(0, local_vocab - 1)
    head_logits = work.gather(-1, local_head_ids).double().masked_fill(~local_head_mask, 0.0)
    head_logits = _tp_differentiable_all_reduce_sum(head_logits, tp_group)
    head = head_logits - log_z.unsqueeze(-1)

    local_sampled_mask = (sampled_ids >= vocab_start) & (sampled_ids < vocab_end)
    local_sampled_ids = (sampled_ids - vocab_start).clamp(0, local_vocab - 1)
    sampled_logits = work.gather(-1, local_sampled_ids.unsqueeze(-1)).squeeze(-1).double()
    sampled_logits = sampled_logits.masked_fill(~local_sampled_mask, 0.0)
    sampled_logits = _tp_differentiable_all_reduce_sum(sampled_logits, tp_group)
    sampled = sampled_logits - log_z

    has_tail = mu_tail > 0
    if ids.shape[-1] == total_vocab:  # the head is the whole vocabulary: no tail
        log_tail = torch.zeros_like(log_z)
    else:
        # Rows with zero sampler tail mass do not use the tail; give them finite dummy logits
        # before logsumexp so all-(-inf) tail logits cannot produce NaN gradients in backward.
        # Under TP, use scatter_add_ so clamped out-of-shard IDs (0 or local_vocab - 1) cannot overwrite True.
        is_head_local = (
            torch.zeros(work.shape, dtype=torch.int32, device=work.device)
            .scatter_add_(-1, local_head_ids, local_head_mask.to(torch.int32))
            > 0
        )
        local_tail_logits = work.masked_fill(is_head_local, float("-inf"))
        if tp_group is None or not (dist.is_available() and dist.is_initialized() and dist.get_world_size(tp_group) > 1):
            tail_work = torch.where(has_tail.unsqueeze(-1), local_tail_logits, 0.0)
            log_tail = torch.where(has_tail, tail_work.logsumexp(-1).double() - log_z, 0.0)
        else:
            # Stable distributed logsumexp over the tail across TP ranks.
            tail_max = local_tail_logits.max(-1, keepdim=True).values.detach()
            _tp_all_reduce(tail_max, dist.ReduceOp.MAX, tp_group)
            safe_tail_max = torch.where(has_tail.unsqueeze(-1) & torch.isfinite(tail_max), tail_max, 0.0)
            shifted_tail = torch.where(has_tail.unsqueeze(-1), local_tail_logits - safe_tail_max, float("-inf"))
            local_tail_sum = shifted_tail.exp().double().sum(-1)
            total_tail_sum = _tp_differentiable_all_reduce_sum(local_tail_sum, tp_group)
            safe_tail_sum = torch.where(has_tail, total_tail_sum, 1.0)
            log_tail = torch.where(has_tail, safe_tail_sum.log() + safe_tail_max.squeeze(-1).double() - log_z, 0.0)

    w_head, w_tail = log_mu.exp(), mu_tail
    has_head = w_head > 0
    # KL(mu || model); categories without sampler mass contribute zero
    kl = (w_head * torch.where(has_head, log_mu - head, 0.0)).sum(-1)
    kl = kl + w_tail * torch.where(has_tail, w_tail.clamp_min(torch.finfo(torch.float64).tiny).log() - log_tail, 0.0)
    if anchor_head is None:
        return sampled, kl, head.float(), log_tail.float()

    # Var_{v ~ mu}[log model(v) - log anchor(v)]
    d_head = torch.where(has_head, head - anchor_head.double(), 0.0)
    d_tail = torch.where(has_tail, log_tail - anchor_tail.double(), 0.0)
    mean = (w_head * d_head).sum(-1) + w_tail * d_tail
    var = (w_head * torch.where(has_head, d_head - mean.unsqueeze(-1), 0.0).square()).sum(-1)
    var = var + w_tail * torch.where(has_tail, d_tail - mean, 0.0).square()
    return sampled, kl, var


def partition_statistics(
    logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_log_probs: torch.Tensor,
    sampled_ids: torch.Tensor,
    support_complete: torch.Tensor | None = None,
    anchor_head_log_probs: torch.Tensor | None = None,
    anchor_tail_log_prob: torch.Tensor | None = None,
    chunk_size: int = CHUNK_SIZE,
    *,
    temperature: float = 1.0,
    tp_group=None,
) -> dict[str, torch.Tensor]:
    """Sampled-token log-probability, KL to the sampler and NPO variance of a model, per row.

    Args:
        logits: Model logits, shape (N, V_local), with or without gradient.
        topk_ids: Sampler head token ids, shape (N, K), unique per row (global vocab ids).
        topk_log_probs: Sampler log-probabilities of ``topk_ids``, shape (N, K); -inf is allowed.
        sampled_ids: The token each row predicts, shape (N,) (global vocab ids).
        support_complete: Rows whose head holds all of the sampler's mass, shape (N,), bool.
        anchor_head_log_probs: Anchor log-probabilities of ``topk_ids``, shape (N, K).
        anchor_tail_log_prob: Anchor log-probability of the tail bucket, shape (N,).
        chunk_size: Rows per recomputed workspace chunk (<= 0 disables chunking).
        temperature: Rollout temperature divisor applied to ``logits``.
        tp_group: Optional Megatron tensor-parallel process group for vocab-parallel logits.

    Returns:
        ``log_probs`` and ``kl`` (FP64, shape (N,)). With the anchor, ``var`` (FP64, shape (N,));
        without it, ``head_log_probs`` (N, K) and ``tail_log_prob`` (N,) of the model in FP32,
        which is what a later call takes as the anchor.
    """
    n, local_vocab = logits.shape
    if tp_group is not None and dist.is_available() and dist.is_initialized():
        tp_rank = dist.get_rank(tp_group)
        tp_size = dist.get_world_size(tp_group)
    else:
        tp_rank, tp_size = 0, 1
    vocab_start = tp_rank * local_vocab
    full_vocab = tp_size * local_vocab

    if topk_ids.shape != topk_log_probs.shape or topk_ids.shape[0] != n or not 0 < topk_ids.shape[1] <= full_vocab:
        raise ValueError("NPO needs logits (N, V) and sampler heads (N, K) with K <= V.")
    ids, sampled_ids = topk_ids.long(), sampled_ids.long()
    log_mu = topk_log_probs.detach().double()
    log_mass = log_mu.logsumexp(-1)
    if not torch.isfinite(log_mass).all() or (log_mass > math.log1p(1e-4)).any():
        raise ValueError("The sampler head must have positive probability mass, at most one.")
    # A head that holds the whole mass is normalized (recorded FP32 probabilities sum to about one).
    whole = log_mass > 0
    if topk_ids.shape[1] == full_vocab:
        whole = torch.ones_like(whole)
    elif support_complete is not None:
        whole = whole | support_complete.bool()
    log_mu = log_mu - torch.where(whole, log_mass, 0.0).unsqueeze(-1)
    mu_tail = torch.where(whole, 0.0, -torch.expm1(log_mass))

    with_anchor = anchor_head_log_probs is not None
    step = chunk_size if chunk_size > 0 else max(n, 1)
    outputs = []
    if n > 0:
        tensors = [logits, ids, log_mu, mu_tail, sampled_ids]
        if with_anchor:
            tensors += [anchor_head_log_probs.detach(), anchor_tail_log_prob.detach()]
        chunks = zip(*(t.split(step, dim=0) for t in tensors), strict=True)

        def _chunk_fn(*chunk_args):
            return _partition_stats(
                *chunk_args,
                temperature=temperature,
                tp_group=tp_group,
                vocab_start=vocab_start,
                full_vocab=full_vocab,
            )

        for args in chunks:
            if torch.is_grad_enabled() and logits.requires_grad:
                outputs.append(checkpoint(_chunk_fn, *args, use_reentrant=False))
            else:
                outputs.append(_chunk_fn(*args))
    names = ("log_probs", "kl", "var") if with_anchor else ("log_probs", "kl", "head_log_probs", "tail_log_prob")
    if not outputs:
        zero = logits.sum(-1, dtype=torch.float64) * 0
        return {
            name: zero.new_zeros((0, topk_ids.shape[1]), dtype=torch.float32)
            if name == "head_log_probs"
            else (zero.new_zeros((0,), dtype=torch.float32) if name == "tail_log_prob" else zero)
            for name in names
        }
    return {name: torch.cat(values) for name, values in zip(names, zip(*outputs, strict=True), strict=True)}


def compute_npo_token_loss(
    log_probs: torch.Tensor,
    anchor_log_probs: torch.Tensor,
    kl: torch.Tensor,
    anchor_kl: torch.Tensor,
    var: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token NPO loss ``-A * h + Var / 2`` and detached per-token diagnostic tensors.

    All inputs are 1D tensors aligned on response tokens. Computation is done in FP64 to match
    the paper and avoid catastrophic cancellation in ``kl - anchor_kl``.
    """
    log_prob_d = log_probs.double()
    anchor_log_prob_d = anchor_log_probs.double()
    kl_d = kl.double()
    anchor_kl_d = anchor_kl.double()
    var_d = var.double()
    adv_d = advantages.detach().double()

    log_ratio = log_prob_d - anchor_log_prob_d
    h = log_ratio + kl_d - anchor_kl_d
    token_loss = -adv_d * h + var_d / 2.0
    if mask is not None:
        token_loss = torch.where(mask.bool(), token_loss, 0.0)
    if not torch.isfinite(token_loss).all():
        raise ValueError("The NPO loss is not finite on a response token.")

    diagnostics = {
        "npo_var": var_d.detach(),
        "npo_kl": kl_d.detach(),
        "npo_anchor_kl": anchor_kl_d.detach(),
        "npo_log_ratio": log_ratio.detach(),
        "npo_log_ratio_abs": log_ratio.abs().detach(),
    }
    return token_loss, diagnostics
