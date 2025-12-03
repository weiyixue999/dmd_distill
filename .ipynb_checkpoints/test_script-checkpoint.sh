export MASTER_ADDR=localhost
export MASTER_PORT=29600
torchrun --nnodes=1 --nproc_per_node=2 \
--rdzv_id=5235 \
--rdzv_backend=c10d \
--rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
train.py \
--config_path configs/ours_dmd_final.yaml \
--logdir logs/ours_dmd_final \
--no_visualize \
--disable-wandb