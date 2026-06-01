#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

#SBATCH --job-name=duomo_world
#SBATCH --output=logs/duomo_world.out
#SBATCH --time=7-00:00:00
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=1024G
#SBATCH --signal=USR1@90   # Send SIGUSR1 90 seconds before preemption/timeout

# Print allocated GPU info
echo "Checking allocated GPU(s) with nvidia-smi:"
nvidia-smi
echo ""

# Trap slurm signal to cleanup
cleanup() {
  echo "Cleaning up before exit..."
  # Add any needed cleanup here:
  # e.g., stop training, save checkpoint, clean temporary files
  pkill -P $$   # kills only processes spawned by the script (e.g., python train.py).
}
trap 'cleanup; exit 0' USR1
trap 'cleanup; exit 1' TERM


# Load modules or activate environment
export PYTHONPATH=$(pwd)
conda activate duomo


# Run your training script
python -m torch.distributed.run --nproc_per_node=8 -m src.run diffusion_recipes.WorldSpaceTrainer \
    --launcher pytorch \
    trainer.ddp=True \
    artifacts_dir='data/duomo_world' \
    trainer.num_iterations=1000000 \
    data.batch_size=32 \
    data.num_workers=12 \
