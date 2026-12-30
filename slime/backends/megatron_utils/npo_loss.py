from argparse import Namespace
from collections.abc import Callable

import torch
from megatron.core import mpu

from slime.data.tensor import TensorRef
from slime.utils.npo import compute_npo_token_loss
from slime.utils.npo import partition_statistics as npo_partition_statistics
from slime.utils.types import RolloutBatch

from .cp_utils import slice_log_prob_with_cp
from .loss import _maybe_capture_log_probs, get_responses


def _get_npo_local_topk(args, ids, sampler_head, total_lengths, response_lengths):
    if ids is None or sampler_head is None:
        raise ValueError(
            "NPO requires sampler top-k ids and top-k logprobs (rollout_topk_token_ids / rollout_topk_log_probs)."
        )
    cp_size = mpu.get_context_parallel_world_size()
    if args.allgather_cp and cp_size > 1:
        raise ValueError("--use-npo does not support --allgather-cp with context parallelism.")

    # Resident values were CP-sliced by the actor. Disk references stay full
    # until this microbatch, then read only this rank's zigzag response rows.
    def local_heads(values):
        return [
            (
                (value[:] if cp_size == 1 else slice_log_prob_with_cp(value, total, response))
                if isinstance(value, TensorRef)
                else value
            )
            for value, total, response in zip(values, total_lengths, response_lengths, strict=True)
        ]

    return local_heads(ids), local_heads(sampler_head)


def get_npo_anchor_stats(
    logits: torch.Tensor,
    *,
    args: Namespace,
    unconcat_tokens: list[torch.Tensor],
    total_lengths: list[int],
    response_lengths: list[int],
    rollout_topk_token_ids: list[torch.Tensor | TensorRef],
    rollout_topk_log_probs: list[torch.Tensor | TensorRef],
    with_entropy: bool = False,
    non_loss_data: bool = True,
) -> tuple[torch.Tensor, dict[str, list[torch.Tensor]]]:
    """Compute anchor-side NPO partition statistics during the no-grad anchor forward pass.

    Returns per-sample tensors (in zigzag-CP order) for ``npo_anchor_log_probs``, ``npo_anchor_kl``,
    ``npo_anchor_head_log_probs`` (FP32), and ``npo_anchor_tail_log_prob`` (FP32).
    """
    assert non_loss_data
    ids, sampler_head = _get_npo_local_topk(
        args, rollout_topk_token_ids, rollout_topk_log_probs, total_lengths, response_lengths
    )
    tp_group = mpu.get_tensor_model_parallel_group()
    chunk_size = args.log_probs_chunk_size
    temperature = getattr(args, "rollout_temperature", 1.0)

    res: dict[str, list[torch.Tensor]] = {
        "npo_anchor_log_probs": [],
        "npo_anchor_kl": [],
        "npo_anchor_head_log_probs": [],
        "npo_anchor_tail_log_prob": [],
    }
    for (rows, sampled_tokens), head_ids, log_mu in zip(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=unconcat_tokens,
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            apply_temperature=False,
        ),
        ids,
        sampler_head,
        strict=True,
    ):
        head_ids = head_ids.to(device=logits.device, dtype=torch.long, non_blocking=True)
        log_mu = log_mu.to(device=logits.device, non_blocking=True)
        stats = npo_partition_statistics(
            rows,
            head_ids,
            log_mu,
            sampled_tokens,
            chunk_size=chunk_size,
            temperature=temperature,
            tp_group=tp_group,
        )
        res["npo_anchor_log_probs"].append(stats["log_probs"].detach())
        res["npo_anchor_kl"].append(stats["kl"].detach())
        res["npo_anchor_head_log_probs"].append(stats["head_log_probs"].detach())
        res["npo_anchor_tail_log_prob"].append(stats["tail_log_prob"].detach())

    return torch.empty((0,), device=logits.device), res


def npo_policy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute NPO mirror-descent policy loss and diagnostic metrics.

    Expects anchor statistics ``npo_anchor_log_probs``, ``npo_anchor_kl``,
    ``npo_anchor_head_log_probs``, and ``npo_anchor_tail_log_prob`` in ``batch``
    (produced by the frozen-anchor forward pass before updates).
    """
    required = (
        "npo_anchor_log_probs",
        "npo_anchor_kl",
        "npo_anchor_head_log_probs",
        "npo_anchor_tail_log_prob",
    )
    if any(batch.get(k) is None for k in required):
        raise RuntimeError("NPO requires the anchor forward pass of this batch before the policy update.")

    total_lengths = batch["total_lengths"]
    response_lengths = batch["response_lengths"]
    ids, sampler_head = _get_npo_local_topk(
        args,
        batch.get("rollout_topk_token_ids"),
        batch.get("rollout_topk_log_probs"),
        total_lengths,
        response_lengths,
    )
    anchor_heads = batch["npo_anchor_head_log_probs"]
    anchor_tails = batch["npo_anchor_tail_log_prob"]

    tp_group = mpu.get_tensor_model_parallel_group()
    chunk_size = args.log_probs_chunk_size
    temperature = getattr(args, "rollout_temperature", 1.0)

    res: dict[str, list[torch.Tensor]] = {"log_probs": [], "kl": [], "var": []}
    for (rows, sampled_tokens), head_ids, log_mu, a_head, a_tail in zip(
        get_responses(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            apply_temperature=False,
        ),
        ids,
        sampler_head,
        anchor_heads,
        anchor_tails,
        strict=True,
    ):
        head_ids = head_ids.to(device=logits.device, dtype=torch.long, non_blocking=True)
        log_mu = log_mu.to(device=logits.device, non_blocking=True)
        a_head = a_head.to(device=logits.device, non_blocking=True)
        a_tail = a_tail.to(device=logits.device, non_blocking=True)
        stats = npo_partition_statistics(
            rows,
            head_ids,
            log_mu,
            sampled_tokens,
            anchor_head_log_probs=a_head,
            anchor_tail_log_prob=a_tail,
            chunk_size=chunk_size,
            temperature=temperature,
            tp_group=tp_group,
        )
        res["log_probs"].append(stats["log_probs"])
        res["kl"].append(stats["kl"])
        res["var"].append(stats["var"])

    _maybe_capture_log_probs(batch, [lp.float() for lp in res["log_probs"]])

    log_probs = torch.cat(res["log_probs"], dim=0)
    kl = torch.cat(res["kl"], dim=0)
    var = torch.cat(res["var"], dim=0)
    anchor_log_probs = torch.cat(batch["npo_anchor_log_probs"], dim=0).to(device=logits.device)
    anchor_kl = torch.cat(batch["npo_anchor_kl"], dim=0).to(device=logits.device)
    advantages = torch.cat(batch["advantages"], dim=0).to(device=logits.device)

    token_loss, diagnostics = compute_npo_token_loss(
        log_probs=log_probs,
        anchor_log_probs=anchor_log_probs,
        kl=kl,
        anchor_kl=anchor_kl,
        var=var,
        advantages=advantages,
    )
    loss = sum_of_sample_mean(token_loss).float()
    if log_probs.numel() == 0:
        loss = loss + 0 * logits.sum()

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": loss.clone().detach(),
    }
    for name, value in diagnostics.items():
        reported_loss[name] = sum_of_sample_mean(value).float().detach()

    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_log_probs = torch.cat(batch["rollout_log_probs"], dim=0)
        reported_loss["train_rollout_logprob_abs_diff"] = (
            sum_of_sample_mean((log_probs.float() - rollout_log_probs).abs()).clone().detach()
        )

    return loss, reported_loss
