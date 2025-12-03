export MASTER_ADDR=localhost
export MASTER_PORT=29400
torchrun --nnodes=1 --nproc_per_node=8 \
--rdzv_id=5235 \
--rdzv_backend=c10d \
--rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
test.py \
--config_path configs/ours_dmd_abla.yaml \
--logdir logs/ours_dmd_abla \
--abla \
--no_visualize \
--disable-wandb