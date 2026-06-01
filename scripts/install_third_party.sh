#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

set -e  # Exit immediately if any command fails

# Create the directory if it doesn't exist
mkdir -p third_party

# --- Install PromptHMR ---
if [ ! -d "third_party/PromptHMR" ]; then
    echo "Cloning PromptHMR..."
    git clone https://github.com/yufu-wang/PromptHMR.git third_party/PromptHMR
    
    # Navigate into the folder
    cd third_party/PromptHMR
    git checkout 2a1c013f54fe9588d1019ad9779961045cf76f65
    
    # Go back to root
    cd ../..
    echo "PromptHMR installed."
else
    echo "PromptHMR already exists."
fi

# --- Install GVHMR ---
if [ ! -d "third_party/GVHMR" ]; then
    echo "Cloning GVHMR..."
    git clone https://github.com/zju3dv/GVHMR.git third_party/GVHMR
    
    cd third_party/GVHMR
    git checkout 088caff492aa38c2d82cea363b78a3c65a83118f
    
    cd ../..
    echo "GVHMR installed."
else
    echo "GVHMR already exists."
fi