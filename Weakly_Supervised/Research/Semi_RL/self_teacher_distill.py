import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, kl_penalty
from verl.utils.metric import AggregationType, Metric
from verl.workers.config import ActorConfig
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding


def self_teacher_ppo_loss(
    config: ActorConfig,
    self_teacher_config,
    model_output=None,
    data: TensorDict = None,
    dp_group=None,
):
    """PPO loss with an auxiliary self-teacher KL term on selected response tokens."""

    policy_loss, metrics = ppo_loss(config, model_output, data, dp_group)

    teacher_log_probs = data.get("teacher_response_logprobs", None)
    distill_mask = data.get("self_teacher_distill_mask", None)
    if teacher_log_probs is None or distill_mask is None:
        return policy_loss, metrics

    if teacher_log_probs.dim() == 3 and teacher_log_probs.shape[-1] == 1:
        teacher_log_probs = teacher_log_probs.squeeze(-1)

    response_mask = data["response_mask"].to(torch.bool)
    sample_mask = distill_mask.to(torch.bool)
    if sample_mask.dim() != 1:
        sample_mask = sample_mask.view(-1)
    token_mask = response_mask & sample_mask.unsqueeze(1)

    metrics["self_teacher/samples"] = int(sample_mask.sum().item())
    metrics["self_teacher/tokens"] = int(token_mask.sum().item())

    if not token_mask.any():
        metrics["self_teacher/coef"] = float(self_teacher_config.get("coef", 0.0))
        return policy_loss, metrics

    student_log_probs = no_padding_2_padding(model_output["log_probs"], data)
    kl_mode = self_teacher_config.get("kl_penalty", "k1")
    self_teacher_losses = kl_penalty(
        logprob=student_log_probs,
        ref_logprob=teacher_log_probs,
        kl_penalty=kl_mode,
    )

    loss_max_clamp = self_teacher_config.get("loss_max_clamp", None)
    if loss_max_clamp is not None:
        self_teacher_losses = self_teacher_losses.clamp(min=-loss_max_clamp, max=loss_max_clamp)

    aux_loss = agg_loss(
        loss_mat=self_teacher_losses,
        loss_mask=token_mask,
        loss_agg_mode=config.loss_agg_mode,
        **config.global_batch_info,
    )

    coef = float(self_teacher_config.get("coef", 1.0))
    policy_loss = policy_loss + coef * aux_loss

    masked_losses = self_teacher_losses[token_mask]
    metrics["self_teacher/coef"] = coef
    metrics["self_teacher/loss"] = Metric(value=aux_loss, aggregation=AggregationType.SUM)
    metrics["self_teacher/loss_mean"] = masked_losses.mean().detach().item()
    metrics["self_teacher/loss_abs_mean"] = masked_losses.abs().mean().detach().item()

    return policy_loss, metrics
