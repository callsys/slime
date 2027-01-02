"""CPU unit tests for Nesterov Policy Optimization (NPO, arXiv:2612.41057)."""

import math
from argparse import Namespace

import pytest
import torch
import torch.distributed as dist

from slime.utils import npo
from slime.utils.score_centering import get_sampler_topk, needs_sampler_topk, score_centering_request

NUM_GPUS = 0
VOCAB, K = 11, 4


def _sampler_head(logits, k=K):
    """Top-k head of a sampler with these logits."""
    log_probs = torch.log_softmax(logits.double(), -1)
    values, ids = log_probs.topk(k, -1)
    return ids, values.float()


def _reference(logits, anchor_logits, ids, log_mu, sampled, temperature=1.0):
    """Exact NPO statistics by direct enumeration of the partition {head tokens, tail} in FP64."""
    out = []
    for row in range(logits.shape[0]):
        mu = log_mu[row].double().exp()
        tail_ids = [v for v in range(VOCAB) if v not in ids[row].tolist()]
        mu = torch.cat([mu, (1 - mu.sum()).reshape(1)])

        def partition(row_logits, head=ids[row], tail=tail_ids):
            p = torch.softmax(row_logits.double() / temperature, -1)
            return torch.cat([p[head], p[tail].sum().reshape(1)]).log()

        pi, phi = partition(logits[row]), partition(anchor_logits[row])
        kl_pi, kl_phi = (mu * (mu.log() - pi)).sum(), (mu * (mu.log() - phi)).sum()
        d = pi - phi
        var = (mu * (d - (mu * d).sum()) ** 2).sum()
        log_ratio = (
            torch.log_softmax(logits[row].double() / temperature, -1)
            - torch.log_softmax(anchor_logits[row].double() / temperature, -1)
        )[sampled[row]]
        out.append((log_ratio + kl_pi - kl_phi, var))
    return torch.stack([h for h, _ in out]), torch.stack([v for _, v in out])


def _npo_args(**overrides):
    defaults = dict(
        train_backend="megatron",
        use_npo=True,
        npo_beta=0.99,
        npo_alpha=0.9,
        npo_top_k=128,
        use_score_centering=False,
        score_centering_top_k=128,
        rollout_temperature=1.0,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        loss_type="policy_loss",
        calculate_per_token_loss=True,
        use_kl_loss=False,
        kl_loss_coef=0.0,
        kl_coef=0.0,
        entropy_coef=0.0,
        use_tis=False,
        use_opd=False,
        use_opsm=False,
        get_mismatch_metrics=False,
        use_unbiased_kl=False,
        custom_pg_loss_reducer_function_path=None,
        rollout_logprob_server_url=None,
        custom_generate_function_path=None,
        advantage_estimator="grpo",
    )
    return Namespace(**(defaults | overrides))


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_partition_statistics_match_direct_enumeration_and_backpropagate(temperature):
    torch.manual_seed(0)
    n = 9
    sampler, anchor_logits = torch.randn(n, VOCAB), torch.randn(n, VOCAB)
    logits = torch.randn(n, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(sampler)
    sampled = torch.randint(0, VOCAB, (n,))

    anchor = npo.partition_statistics(anchor_logits, ids, log_mu, sampled, temperature=temperature)
    assert anchor["head_log_probs"].shape == (n, K) and not anchor["kl"].requires_grad
    # Two rows per chunk: result must not depend on chunking.
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        None,
        anchor["head_log_probs"].double(),
        anchor["tail_log_prob"].double(),
        chunk_size=2,
        temperature=temperature,
    )
    h = policy["log_probs"] - anchor["log_probs"] + policy["kl"] - anchor["kl"]
    h_ref, var_ref = _reference(logits, anchor_logits.double(), ids, log_mu, sampled, temperature=temperature)
    torch.testing.assert_close(h, h_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(policy["var"], var_ref, atol=1e-5, rtol=1e-5)
    assert (policy["var"] >= 0).all() and (policy["kl"] >= -1e-9).all()

    advantages = torch.randn(n, dtype=torch.float64)
    token_loss, diagnostics = npo.compute_npo_token_loss(
        policy["log_probs"], anchor["log_probs"], policy["kl"], anchor["kl"], policy["var"], advantages
    )
    ref_loss = -advantages * h_ref + var_ref / 2.0
    torch.testing.assert_close(token_loss, ref_loss, atol=1e-5, rtol=1e-5)
    assert {"npo_var", "npo_kl", "npo_anchor_kl", "npo_log_ratio", "npo_log_ratio_abs"} == set(diagnostics)

    (grad,) = torch.autograd.grad(token_loss.sum(), logits)
    (grad_ref,) = torch.autograd.grad(ref_loss.sum(), logits)
    torch.testing.assert_close(grad, grad_ref, atol=1e-6, rtol=1e-5)


def test_policy_at_the_anchor_has_zero_variance_and_centered_policy_gradient():
    torch.manual_seed(1)
    logits = torch.randn(5, VOCAB, dtype=torch.float64, requires_grad=True)
    ids, log_mu = _sampler_head(torch.randn(5, VOCAB))
    sampled = ids[:, 0]
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled)
    policy = npo.partition_statistics(
        logits, ids, log_mu, sampled, None, anchor["head_log_probs"].double(), anchor["tail_log_prob"].double()
    )
    torch.testing.assert_close(policy["var"], torch.zeros(5, dtype=torch.float64), atol=1e-12, rtol=0)
    (grad_var,) = torch.autograd.grad(policy["var"].sum(), logits, retain_graph=True)
    torch.testing.assert_close(grad_var, torch.zeros_like(grad_var), atol=1e-5, rtol=0)
    # d h / d logits = one_hot(a) - pi + (pi - mu) on the partition: score centered by sampler.
    (grad_h,) = torch.autograd.grad((policy["log_probs"] + policy["kl"]).sum(), logits)
    assert torch.isfinite(grad_h).all() and grad_h.abs().sum() > 0


def test_full_and_complete_heads_have_no_tail():
    torch.manual_seed(2)
    logits = torch.randn(3, VOCAB)
    ids, log_mu = _sampler_head(torch.randn(3, VOCAB), k=VOCAB)
    full = npo.partition_statistics(logits, ids, log_mu, ids[:, 0])
    expected = (
        log_mu.double().exp() * (log_mu.double() - torch.log_softmax(logits.double(), -1).gather(-1, ids))
    ).sum(-1)
    torch.testing.assert_close(full["kl"], expected, atol=1e-5, rtol=1e-5)

    ids, log_mu = _sampler_head(torch.randn(3, VOCAB))
    log_mu = log_mu - log_mu.double().logsumexp(-1, keepdim=True).float()
    complete = npo.partition_statistics(logits, ids, log_mu, ids[:, 0], torch.ones(3, dtype=torch.bool))
    assert torch.isfinite(complete["kl"]).all() and torch.isfinite(complete["tail_log_prob"]).all()
    with pytest.raises(ValueError, match="at most one"):
        npo.partition_statistics(logits, ids, log_mu + 0.1, ids[:, 0])


def test_zero_tail_with_neg_inf_tail_logits_has_finite_grad():
    logits = torch.tensor([[2.0, 1.0, float("-inf")]], dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0, 1]])
    log_mu = torch.tensor([[math.log(0.50003), math.log(0.50002)]], dtype=torch.float32)  # SGLang 1e-4 tolerance
    sampled = torch.tensor([0])
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled, support_complete=torch.tensor([True]))
    policy = npo.partition_statistics(
        logits,
        ids,
        log_mu,
        sampled,
        support_complete=torch.tensor([True]),
        anchor_head_log_probs=anchor["head_log_probs"],
        anchor_tail_log_prob=anchor["tail_log_prob"],
    )
    assert anchor["tail_log_prob"].item() == 0.0
    (grad,) = torch.autograd.grad((policy["log_probs"] + policy["kl"] + policy["var"]).sum(), logits)
    assert torch.isfinite(grad).all() and grad[0, 2].item() == 0.0


def test_empty_input_returns_empty_tensors_with_grad():
    logits = torch.randn(0, VOCAB, dtype=torch.float32, requires_grad=True)
    ids = torch.empty(0, K, dtype=torch.long)
    log_mu = torch.empty(0, K, dtype=torch.float32)
    sampled = torch.empty(0, dtype=torch.long)
    anchor = npo.partition_statistics(logits.detach(), ids, log_mu, sampled)
    assert anchor["head_log_probs"].shape == (0, K)
    assert anchor["tail_log_prob"].shape == (0,)
    policy = npo.partition_statistics(
        logits, ids, log_mu, sampled, None, anchor["head_log_probs"], anchor["tail_log_prob"]
    )
    assert policy["var"].shape == (0,) and policy["log_probs"].shape == (0,)


def test_anchor_swap_follows_recursion_and_restores_policy():
    torch.manual_seed(3)
    policy = torch.nn.Linear(3, 2).to(torch.bfloat16)
    beta, alpha = 0.9, 0.7
    slow = npo.init_slow_average(policy)
    m = {k: v.detach().float().clone() for k, v in policy.named_parameters()}
    for _ in range(5):
        with torch.no_grad():
            for p in policy.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        npo.update_slow_average(policy, slow, beta)
        before = {k: v.detach().clone() for k, v in policy.named_parameters()}
        with npo.anchor_weights(policy, slow, alpha):
            for name, param in policy.named_parameters():
                m[name] = beta * m[name] + (1 - beta) * before[name].float()
                expected = (alpha * before[name].float() + (1 - alpha) * m[name]).to(torch.bfloat16)
                torch.testing.assert_close(param.data, expected, atol=0, rtol=0)
        for name, param in policy.named_parameters():
            assert torch.equal(param.data, before[name])
    assert all(value.dtype == torch.float32 and value.device.type == "cpu" for value in slow.values())

    # Exceptions inside the context still restore theta.
    before = {k: v.detach().clone() for k, v in policy.named_parameters()}
    with pytest.raises(RuntimeError, match="boom"), npo.anchor_weights(policy, slow, alpha):
        raise RuntimeError("boom")
    for name, param in policy.named_parameters():
        assert torch.equal(param.data, before[name])

    # Works with callable param sources (as used by Megatron named_params_and_buffers).
    source = lambda: list(policy.named_parameters())  # noqa: E731
    slow_callable = npo.init_slow_average(source)
    npo.update_slow_average(source, slow_callable, beta)
    with npo.anchor_weights(source, slow_callable, alpha):
        pass

    with pytest.raises(ValueError, match="zero dropout"):
        npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.1)))
    npo.validate_no_dropout(torch.nn.Sequential(torch.nn.Dropout(0.0), torch.nn.Linear(2, 2)))


def test_slow_average_checkpoint_roundtrip_and_validation(tmp_path):
    policy = torch.nn.Linear(3, 2)
    slow = npo.init_slow_average(policy)
    npo.save_slow_average(slow, str(tmp_path), rank=0)
    loaded = npo.load_slow_average(policy, str(tmp_path), rank=0)
    assert loaded is not None and all(torch.equal(loaded[k], slow[k]) for k in slow)
    assert npo.load_slow_average(policy, str(tmp_path / "missing"), rank=0) is None

    # Corrupt key set and dtype must raise rather than silently falling back.
    torch.save({"weight": slow["weight"]}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="keys"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)
    torch.save({k: v.to(torch.bfloat16) for k, v in slow.items()}, tmp_path / "npo_slow_rank_0.pt")
    with pytest.raises(RuntimeError, match="mismatch"):
        npo.load_slow_average(policy, str(tmp_path), rank=0)


def test_config_validation_and_sampler_request():
    valid = _npo_args()
    npo.validate_npo_args(valid)
    assert needs_sampler_topk(valid)
    assert get_sampler_topk(valid) == 128
    assert score_centering_request(valid, {"temperature": 1.0, "top_p": 1.0}) == {
        "return_logprob": True,
        "top_logprobs_num": 128,
    }

    # Disabled NPO skips validation even when other args don't satisfy NPO constraints.
    npo.validate_npo_args(_npo_args(use_npo=False, calculate_per_token_loss=False, use_kl_loss=True))

    for overrides, message in (
        ({"train_backend": "fsdp"}, "Megatron"),
        ({"use_score_centering": True}, "use-score-centering"),
        ({"npo_beta": 0.0}, "npo-beta"),
        ({"npo_beta": 1.0}, "npo-beta"),
        ({"npo_alpha": 0.0}, "npo-alpha"),
        ({"npo_alpha": 1.0}, "npo-alpha"),
        ({"npo_top_k": 0}, "npo-top-k"),
        ({"rollout_top_p": 0.9}, "rollout-top-p"),
        ({"loss_type": "sft_loss"}, "policy_loss"),
        ({"calculate_per_token_loss": False}, "calculate-per-token-loss"),
        ({"use_kl_loss": True}, "use-kl-loss"),
        ({"kl_coef": 0.01}, "kl-coef"),
        ({"entropy_coef": 0.01}, "entropy-coef"),
        ({"use_tis": True}, "use-tis"),
        ({"advantage_estimator": "gspo"}, "mirror-descent"),
        ({"custom_generate_function_path": "slime.rollout.sglang_streaming_rollout.generate_streaming"}, "streaming"),
        ({"allgather_cp": True, "context_parallel_size": 2}, "allgather-cp"),
        ({"use_routing_replay": True}, "use-routing-replay"),
        ({"use_rollout_routing_replay": True}, "use-rollout-routing-replay"),
        ({"compute_advantages_and_returns": False}, "disable-compute-advantages-and-returns"),
    ):
        with pytest.raises(ValueError, match=message):
            npo.validate_npo_args(_npo_args(**overrides))


def test_tp_shard_boundary_head_ids_and_backward_scaling(monkeypatch):
    """Verify TP=2 forward and backward match unsharded reference when head IDs sit on shard boundaries."""
    torch.manual_seed(7)
    tp_size, local_vocab = 2, 6
    full_vocab = tp_size * local_vocab
    n = 4
    full_logits = torch.randn(n, full_vocab, dtype=torch.float64)
    anchor_logits = torch.randn(n, full_vocab, dtype=torch.float64)
    # Place head IDs on both shard boundaries (0, local_vocab - 1, local_vocab, full_vocab - 1)
    # so out-of-shard clamped indices collide with real boundary head IDs.
    ids = torch.tensor(
        [
            [0, local_vocab - 1, local_vocab, full_vocab - 1],
            [0, local_vocab, local_vocab + 1, full_vocab - 1],
            [1, local_vocab - 1, local_vocab, full_vocab - 2],
            [0, 1, local_vocab - 1, full_vocab - 1],
        ],
        dtype=torch.long,
    )
    sampler_logits = torch.randn(n, full_vocab, dtype=torch.float64)
    log_mu = torch.log_softmax(sampler_logits, -1).gather(-1, ids).float()
    sampled = torch.tensor([0, local_vocab - 1, local_vocab, full_vocab - 1], dtype=torch.long)
    advantages = torch.randn(n, dtype=torch.float64)

    # Unsharded reference.
    ref_logits = full_logits.clone().requires_grad_(True)
    ref_anchor = npo.partition_statistics(anchor_logits, ids, log_mu, sampled)
    ref_policy = npo.partition_statistics(
        ref_logits,
        ids,
        log_mu,
        sampled,
        None,
        ref_anchor["head_log_probs"],
        ref_anchor["tail_log_prob"],
    )
    ref_loss, _ = npo.compute_npo_token_loss(
        ref_policy["log_probs"],
        ref_anchor["log_probs"],
        ref_policy["kl"],
        ref_anchor["kl"],
        ref_policy["var"],
        advantages,
    )
    (ref_grad,) = torch.autograd.grad(ref_loss.sum(), ref_logits)

    # Simulate TP=2 collectives in-process across both shards.
    shards = [full_logits[:, r * local_vocab : (r + 1) * local_vocab].clone().requires_grad_(True) for r in range(2)]
    anchor_shards = [anchor_logits[:, r * local_vocab : (r + 1) * local_vocab].clone() for r in range(2)]

    # Run _partition_stats with simulated TP=2 collectives by intercepting dist calls.
    tp_group = object()
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: tp_size if group is tp_group else 1)

    def _run_tp_stats(shard_list, a_head=None, a_tail=None):
        """Simulate TP=2 collectives in-process (including checkpoint recomputation in backward)."""
        recorded: list[list[torch.Tensor]] = []
        ops: list = []

        # Pass 0 + 2 stabilization passes under no_grad so row_max/tail_max and sum_exp/tail_sum converge.
        for rank in range(tp_size):
            monkeypatch.setattr(dist, "get_rank", lambda group=None, r=rank: r)
            step = {"i": 0}

            def capture_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, _r=rank, _s=step):
                idx = _s["i"]
                _s["i"] += 1
                if _r == 0:
                    recorded.append([tensor.detach().clone()])
                    ops.append(op)
                else:
                    recorded[idx].append(tensor.detach().clone())

            monkeypatch.setattr(dist, "all_reduce", capture_all_reduce)
            with torch.no_grad():
                npo.partition_statistics(
                    shard_list[rank], ids, log_mu, sampled, None, a_head, a_tail, chunk_size=0, tp_group=tp_group
                )

        reduced = [
            torch.maximum(pair[0], pair[1]) if op == dist.ReduceOp.MAX else pair[0] + pair[1]
            for pair, op in zip(recorded, ops, strict=True)
        ]
        for _ in range(2):
            next_recorded: list[list[torch.Tensor]] = [[] for _ in reduced]
            for rank in range(tp_size):
                monkeypatch.setattr(dist, "get_rank", lambda group=None, r=rank: r)
                step = {"i": 0}

                def refine_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, _s=step):
                    idx = _s["i"]
                    _s["i"] += 1
                    next_recorded[idx].append(tensor.detach().clone())
                    tensor.copy_(reduced[idx])

                monkeypatch.setattr(dist, "all_reduce", refine_all_reduce)
                with torch.no_grad():
                    npo.partition_statistics(
                        shard_list[rank], ids, log_mu, sampled, None, a_head, a_tail, chunk_size=0, tp_group=tp_group
                    )
            reduced = [
                torch.maximum(pair[0], pair[1]) if op == dist.ReduceOp.MAX else pair[0] + pair[1]
                for pair, op in zip(next_recorded, ops, strict=True)
            ]

        # Replay reduced values cyclically so activation-checkpoint recomputation in backward also works.
        n_collectives = len(reduced)
        outs = []
        for rank in range(tp_size):
            monkeypatch.setattr(dist, "get_rank", lambda group=None, r=rank: r)
            step = {"i": 0}

            def replay_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, _s=step):
                idx = _s["i"] % n_collectives
                _s["i"] += 1
                tensor.copy_(reduced[idx])

            monkeypatch.setattr(dist, "all_reduce", replay_all_reduce)
            outs.append(
                npo.partition_statistics(
                    shard_list[rank], ids, log_mu, sampled, None, a_head, a_tail, chunk_size=0, tp_group=tp_group
                )
            )
        return outs, reduced

    tp_anchors, _ = _run_tp_stats(anchor_shards)
    for key in ("log_probs", "kl", "head_log_probs", "tail_log_prob"):
        torch.testing.assert_close(tp_anchors[0][key], ref_anchor[key], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(tp_anchors[1][key], ref_anchor[key], atol=1e-6, rtol=1e-6)

    tp_policies, policy_reduced = _run_tp_stats(
        shards, tp_anchors[0]["head_log_probs"], tp_anchors[0]["tail_log_prob"]
    )
    tp_grads = []
    for rank in range(tp_size):
        monkeypatch.setattr(dist, "get_rank", lambda group=None, r=rank: r)
        step = {"i": 0}
        n_collectives = len(policy_reduced)

        def replay_bwd(tensor, op=dist.ReduceOp.SUM, group=None, _s=step):
            idx = _s["i"] % n_collectives
            _s["i"] += 1
            tensor.copy_(policy_reduced[idx])

        monkeypatch.setattr(dist, "all_reduce", replay_bwd)
        tp_loss, _ = npo.compute_npo_token_loss(
            tp_policies[rank]["log_probs"],
            tp_anchors[rank]["log_probs"],
            tp_policies[rank]["kl"],
            tp_anchors[rank]["kl"],
            tp_policies[rank]["var"],
            advantages,
        )
        torch.testing.assert_close(tp_loss, ref_loss, atol=1e-6, rtol=1e-6)
        (g,) = torch.autograd.grad(tp_loss.sum(), shards[rank])
        tp_grads.append(g)

    torch.testing.assert_close(torch.cat(tp_grads, dim=-1), ref_grad, atol=1e-6, rtol=1e-6)


def test_npo_anchor_mode_validation():
    args = _npo_args()
    npo.validate_npo_args(args)
    args.npo_anchor_mode = "dist"
    npo.validate_npo_args(args)
    args.npo_anchor_mode = "invalid"
    with pytest.raises(ValueError, match="npo-anchor-mode"):
        npo.validate_npo_args(args)


def test_blend_anchor_stats_matches_param_interpolation_first_order():
    torch.manual_seed(42)
    alpha = 0.9
    eps = 1e-4
    x = torch.randn(6, 8, dtype=torch.float64)
    w_m = torch.randn(8, VOCAB, dtype=torch.float64)
    w_theta = w_m + eps * torch.randn_like(w_m)
    w_phi = alpha * w_theta + (1.0 - alpha) * w_m

    ids, log_mu = _sampler_head(torch.randn(6, VOCAB, dtype=torch.float64))
    sampled = torch.randint(0, VOCAB, (6,))
    adv = torch.randn(6, dtype=torch.float64)

    a_param = npo.partition_statistics(x @ w_phi, ids, log_mu, sampled)
    w_p1 = w_theta.clone().requires_grad_(True)
    s_param = npo.partition_statistics(
        x @ w_p1, ids, log_mu, sampled,
        anchor_head_log_probs=a_param["head_log_probs"],
        anchor_tail_log_prob=a_param["tail_log_prob"],
    )
    loss_param, _ = npo.compute_npo_token_loss(
        s_param["log_probs"], a_param["log_probs"], s_param["kl"], a_param["kl"], s_param["var"], adv
    )
    (grad_param,) = torch.autograd.grad(loss_param.mean(), w_p1)

    a_dist = npo.blend_anchor_stats(
        npo.partition_statistics(x @ w_theta, ids, log_mu, sampled),
        npo.partition_statistics(x @ w_m, ids, log_mu, sampled),
        alpha,
    )
    w_p2 = w_theta.clone().requires_grad_(True)
    s_dist = npo.partition_statistics(
        x @ w_p2, ids, log_mu, sampled,
        anchor_head_log_probs=a_dist["head_log_probs"],
        anchor_tail_log_prob=a_dist["tail_log_prob"],
    )
    loss_dist, _ = npo.compute_npo_token_loss(
        s_dist["log_probs"], a_dist["log_probs"], s_dist["kl"], a_dist["kl"], s_dist["var"], adv
    )
    (grad_dist,) = torch.autograd.grad(loss_dist.mean(), w_p2)

    assert torch.allclose(loss_dist, loss_param, rtol=1e-3, atol=1e-8)
    assert torch.allclose(s_dist["var"], s_param["var"], rtol=1e-2, atol=1e-12)
    assert torch.allclose(grad_dist, grad_param, rtol=1e-4, atol=1e-7)
    assert npo.blend_anchor_stats({}, {}, alpha) == {}
    with pytest.raises(KeyError):
        npo.blend_anchor_stats({"log_probs": s_dist["log_probs"]}, {}, alpha)


def test_blend_anchor_stats_avoids_bf16_underflow():
    torch.manual_seed(7)
    alpha = 0.9
    x = torch.randn(16, 32, dtype=torch.bfloat16)
    w_m = torch.randn(32, VOCAB, dtype=torch.float32)
    w_theta = (w_m + 5e-3 * torch.randn_like(w_m)).to(torch.bfloat16)
    w_m_bf16 = w_m.to(torch.bfloat16)
    w_phi_bf16 = (alpha * w_theta.float() + (1.0 - alpha) * w_m_bf16.float()).to(torch.bfloat16)
    w_phi_fp64 = alpha * w_theta.double() + (1.0 - alpha) * w_m_bf16.double()

    ids, log_mu = _sampler_head(torch.randn(16, VOCAB, dtype=torch.float32))
    sampled = torch.randint(0, VOCAB, (16,))

    a_ref = npo.partition_statistics(x.double() @ w_phi_fp64, ids, log_mu, sampled)
    s_ref = npo.partition_statistics(
        x.double() @ w_theta.double(), ids, log_mu, sampled,
        anchor_head_log_probs=a_ref["head_log_probs"],
        anchor_tail_log_prob=a_ref["tail_log_prob"],
    )
    a_param = npo.partition_statistics(x @ w_phi_bf16, ids, log_mu, sampled)
    s_param = npo.partition_statistics(
        x @ w_theta, ids, log_mu, sampled,
        anchor_head_log_probs=a_param["head_log_probs"],
        anchor_tail_log_prob=a_param["tail_log_prob"],
    )
    a_dist = npo.blend_anchor_stats(
        npo.partition_statistics(x @ w_theta, ids, log_mu, sampled),
        npo.partition_statistics(x @ w_m_bf16, ids, log_mu, sampled),
        alpha,
    )
    s_dist = npo.partition_statistics(
        x @ w_theta, ids, log_mu, sampled,
        anchor_head_log_probs=a_dist["head_log_probs"],
        anchor_tail_log_prob=a_dist["tail_log_prob"],
    )
    assert (s_dist["var"].mean() - s_ref["var"].mean()).abs() < (s_param["var"].mean() - s_ref["var"].mean()).abs() * 0.25
