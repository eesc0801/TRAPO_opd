#!/usr/bin/env bash
set -xeuo pipefail

# Tested successfully on the hiyouga/verl:ngc-th2.6.0-cu126-vllm0.8.4-flashinfer0.2.2-cxx11abi0 image.
# It outperforms the Qwen2 7B base model by two percentage points on the test set of GSM8K.

############################ Quick Config ############################

ROOT=/ossfs/workspace/aml0
MODEL_DATABASE=/ossfs/workspace/aitech_aidata/models/Qwen
SAVE_ROOT=/ossfs/workspace/aitech_aidata

MODEL_NAME=Qwen3-4B-Base
TEACHER_MODEL_NAME=$MODEL_NAME
EXP_NAME=TraPO-semi

TRAIN_FILE=/ossfs/workspace/aml0/code/TraPO/data/ID_data/processed/id_l_1k_u_1k_fixed.parquet
VAL_FILE=/ossfs/workspace/aml0/code/TraPO/data/valid_fixed.parquet

TRAIN_BATCH_SIZE=128
MAX_PROMPT_LENGTH=4096
MAX_RESPONSE_LENGTH=4096
ROLLOUT_N=8

N_GPUS_PER_NODE=8
NNODES=1
TOTAL_EPOCHS=15
SAVE_FREQ=20000
TEST_FREQ=5

WARM_UP_EPOCHS=8
TOPK_RATIO=0.1
SIMILARITY_THRESHOLD=0.4

SELF_TEACHER_ENABLED=True
SELF_TEACHER_COEF=0.2
SELF_TEACHER_KL_PENALTY=k1
SELF_TEACHER_MIN_PASSRATE=0.5

DISTILLATION_ENABLED=True
DISTILLATION_LOSS_MODE=k1
DISTILLATION_USE_TASK_REWARDS=True
DISTILLATION_LOSS_COEF=0.2
DISTILLATION_USE_POLICY_GRADIENT=True
DISTILLATION_LOSS_MAX_CLAMP=10.0
DISTILLATION_SEPARATE_TEACHER_POOL=False
DISTILLATION_SYNC_TEACHER_WITH_STUDENT=True
DISTILLATION_USE_EMA_TEACHER=True
DISTILLATION_EMA_DECAY=0.999
DISTILLATION_EMA_UPDATE_INTERVAL=1

LEARNING_RATE=1e-6
ACTOR_PPO_MINI_BATCH_SIZE=64
ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU=8
LOGPROB_MICRO_BATCH_SIZE_PER_GPU=32
ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE=2
ROLLOUT_GPU_MEMORY_UTILIZATION=0.8

ACTOR_USE_KL_LOSS=True
ACTOR_KL_LOSS_COEF=0.001
ACTOR_KL_LOSS_TYPE=low_var_kl
ACTOR_ENTROPY_COEFF=0

ENABLE_GRADIENT_CHECKPOINTING=True
USE_REMOVE_PADDING=True
ACTOR_PARAM_OFFLOAD=False
ACTOR_OPTIMIZER_OFFLOAD=False
REF_PARAM_OFFLOAD=True

CKPT_DIR=$SAVE_ROOT/ckpt/$MODEL_NAME/$EXP_NAME
OUTPUT_LOG_PATH=$SAVE_ROOT/log/${EXP_NAME}.log

############################ Parameter Groups ############################

DATA=(
    data.train_files=$TRAIN_FILE
    data.val_files=$VAL_FILE
    data.train_batch_size=$TRAIN_BATCH_SIZE
    data.max_prompt_length=$MAX_PROMPT_LENGTH
    data.max_response_length=$MAX_RESPONSE_LENGTH
    data.filter_overlong_prompts=True
    data.truncation='error'
)

MODEL=(
    actor_rollout_ref.model.path=$MODEL_DATABASE/$MODEL_NAME
    actor_rollout_ref.model.enable_gradient_checkpointing=$ENABLE_GRADIENT_CHECKPOINTING
    actor_rollout_ref.model.use_remove_padding=$USE_REMOVE_PADDING
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=$LEARNING_RATE
    actor_rollout_ref.actor.ppo_mini_batch_size=$ACTOR_PPO_MINI_BATCH_SIZE
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ACTOR_PPO_MICRO_BATCH_SIZE_PER_GPU
    actor_rollout_ref.actor.use_kl_loss=$ACTOR_USE_KL_LOSS
    actor_rollout_ref.actor.kl_loss_coef=$ACTOR_KL_LOSS_COEF
    actor_rollout_ref.actor.kl_loss_type=$ACTOR_KL_LOSS_TYPE
    actor_rollout_ref.actor.entropy_coeff=$ACTOR_ENTROPY_COEFF
    actor_rollout_ref.actor.fsdp_config.param_offload=$ACTOR_PARAM_OFFLOAD
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=$ACTOR_OPTIMIZER_OFFLOAD
)

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOGPROB_MICRO_BATCH_SIZE_PER_GPU
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTILIZATION
    actor_rollout_ref.rollout.n=$ROLLOUT_N
)

REFERENCE=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOGPROB_MICRO_BATCH_SIZE_PER_GPU
    actor_rollout_ref.ref.fsdp_config.param_offload=$REF_PARAM_OFFLOAD
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

SEMI_SUPERVISED=(
    trainer.train_mode="semi-supervised"
    +trainer.warm_up=$WARM_UP_EPOCHS
    +trainer.update_db=True
    +trainer.topk=$TOPK_RATIO
    +trainer.thres=$SIMILARITY_THRESHOLD
)

SELF_TEACHER=(
    +trainer.self_teacher_distill.enabled=$SELF_TEACHER_ENABLED
    +trainer.self_teacher_distill.coef=$SELF_TEACHER_COEF
    +trainer.self_teacher_distill.kl_penalty=$SELF_TEACHER_KL_PENALTY
    +trainer.self_teacher_distill.min_passrate=$SELF_TEACHER_MIN_PASSRATE
)

DISTILLATION=(
    +distillation.enabled=$DISTILLATION_ENABLED
    +distillation.teacher_model.model_path=$MODEL_DATABASE/$TEACHER_MODEL_NAME
    +distillation.teacher_model.enable_resource_pool=$DISTILLATION_SEPARATE_TEACHER_POOL
    +distillation.teacher_model.sync_with_student=$DISTILLATION_SYNC_TEACHER_WITH_STUDENT
    +distillation.teacher_model.use_ema_teacher=$DISTILLATION_USE_EMA_TEACHER
    +distillation.teacher_model.ema_decay=$DISTILLATION_EMA_DECAY
    +distillation.teacher_model.ema_update_interval=$DISTILLATION_EMA_UPDATE_INTERVAL
    +distillation.distillation_loss.loss_mode=$DISTILLATION_LOSS_MODE
    +distillation.distillation_loss.use_task_rewards=$DISTILLATION_USE_TASK_REWARDS
    +distillation.distillation_loss.distillation_loss_coef=$DISTILLATION_LOSS_COEF
    +distillation.distillation_loss.use_policy_gradient=$DISTILLATION_USE_POLICY_GRADIENT
    +distillation.distillation_loss.loss_max_clamp=$DISTILLATION_LOSS_MAX_CLAMP
)

TRAINER=(
    trainer.critic_warmup=1
    trainer.logger='["console"]'
    trainer.project_name=$EXP_NAME
    trainer.experiment_name=$EXP_NAME
    trainer.output_log_path=$OUTPUT_LOG_PATH
    trainer.default_local_dir=$CKPT_DIR
    trainer.max_actor_ckpt_to_keep=2
    trainer.n_gpus_per_node=$N_GPUS_PER_NODE
    trainer.nnodes=$NNODES
    trainer.save_freq=$SAVE_FREQ
    trainer.test_freq=$TEST_FREQ
    trainer.total_epochs=$TOTAL_EPOCHS
)

############################ Launch ############################

python3 -m Weakly_Supervised.wsl_main \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REFERENCE[@]}" \
    "${ALGORITHM[@]}" \
    "${SEMI_SUPERVISED[@]}" \
    "${SELF_TEACHER[@]}" \
    "${DISTILLATION[@]}" \
    "${TRAINER[@]}" \
    "$@"
