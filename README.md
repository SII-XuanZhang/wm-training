# World Model Training

This repository contains the RL training code for the paper:

> **Internalizing the Future: A Unified Agentic Training Paradigm for World Model Planning**

## Acknowledgement

This codebase is built upon the open-source [verl-agent](https://github.com/langfengQ/verl-agent) repository. We thank the authors for their excellent work.

## Quick Start

### 1. Installation

Please follow the installation instructions from [verl-agent](https://github.com/langfengQ/verl-agent) to set up the environment.

### 2. SFT Training

To start supervised fine-tuning (SFT), run the following script:

```bash
bash examples/sft/search/sft_search_utu2b_nnodes.sh <master_addr> <master_port> <nnodes> <node_rank> <nproc_per_node>
```

**Parameters:**
- `master_addr`: Master node address
- `master_port`: Master node port
- `nnodes`: Number of nodes
- `node_rank`: Current node rank
- `nproc_per_node`: Number of GPUs per node

**Before running**, modify the following variables in the script:
- `pretrain_model`: Path to the pretrained model
- `save_path`: Path to save checkpoints
- `train_files`: Path to SFT training data (parquet format)
- `test_files`: Path to SFT validation data (parquet format)

### 3. RL Training

To start reinforcement learning training, run the following script:

```bash
bash examples/utu/run_search_imaginary_wiki.sh [ENGINE]
```

**Parameters:**
- `ENGINE`: Inference engine, default is `vllm`

**Before running**, modify the following variables in the script:
- `EXPERINMENT_NAME`: Your experiment name
- `MODEL_PATH`: Path to the SFT model checkpoint
- `TRAIN_DATA`: Path to RL training data (parquet format)
- `VAL_DATA`: Path to RL validation data (parquet format)
- `save_path`: Path to save checkpoints
- `env.search.search_url`: URL of your retrieval service

**Key configurations:**
- `train_data_size`: Training batch size (default: 256)
- `val_data_size`: Validation batch size (default: 512)
- `group_size`: Number of rollouts per group (default: 5)
- `trainer.nnodes`: Number of nodes (default: 2)
- `trainer.n_gpus_per_node`: Number of GPUs per node (default: 8)
