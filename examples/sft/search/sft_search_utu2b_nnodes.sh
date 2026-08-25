set -x


master_addr=${1}
master_port=${2}
nnodes=${3}
node_rank=${4}
nproc_per_node=${5}

echo "INFO ON NODE [${node_rank}]: master_addr=${master_addr}, master_port=${master_port}, nnodes=${nnodes}, nproc_per_node=${nproc_per_node}"

# nproc_per_node=8

model_name="Model"
pretrain_model="model_path"
save_path="save_path"

train_files="path_to_sft_dataset/train.parquet"
test_files="path_to_sft_dataset/test.parquet"

export HYDRA_FULL_ERROR=1

torchrun --nnodes="$nnodes" \
    --nproc_per_node="$nproc_per_node" \
    --node_rank="$node_rank" \
    --master_addr="$master_addr" \
    --master_port="$master_port" \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=$train_files \
    data.val_files=$test_files \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys="['prompt']" \
    +data.response_dict_keys="['response']" \
    data.micro_batch_size=$nproc_per_node \
    data.micro_batch_size_per_gpu=1 \
    data.max_length=18000 \
    optim.lr=5e-5 \
    model.partial_pretrain="$pretrain_model" \
    model.use_liger=true \
    model.enable_gradient_checkpointing=true \
    trainer.default_local_dir="$save_path" \
    trainer.project_name="$model_name-sft" \
    trainer.experiment_name="search-sft-$model_name" \
    trainer.total_epochs=2 \
    trainer.logger="['console','wandb','swanlab']" \
    trainer.default_hdfs_dir=null

