export MASTER_ADDR=localhost
export MASTER_PORT=29500
torchrun --nnodes=1 --nproc_per_node=2 \
--rdzv_id=5235 \
--rdzv_backend=c10d \
--rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
train.py \
--config_path configs/cfg_wo_warp.yaml \
--logdir logs/cfg_wo_warp \
--no_visualize \
--disable-wandb