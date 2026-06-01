#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

urle () { [[ "${1}" ]] || return 1; local LANG=C i x; for (( i = 0; i < ${#1}; i++ )); do x="${1:i:1}"; [[ "${x}" == [a-zA-Z0-9.~-] ]] && echo -n "${x}" || printf '%%%02X' "'${x}"; done; echo; }

# # SMPL-X model
echo -e "\nYou need to register at https://egobody.ethz.ch/data/"
read -p "Username (egobody):" username
read -p "Password (egobody):" password
read -p "Enter the target directory: " target_dir
username=$(urle $username)
password=$(urle $password)

# 1. Create the target directory if it doesn't exist, then step into it
mkdir -p "$target_dir"
cd "$target_dir" || { echo "Error: Could not navigate to directory $target_dir"; exit 1; }

# 2. Hardcode the files you want to download here.
# Just add or remove filenames inside the parentheses (separated by spaces or newlines).
files=(
    "data_info_release.csv"
    "data_splits.csv"
    "calibrations.zip"
    "egocentric_color.zip"  
    "kinect_cam_params.zip"
    "smplx_interactee_test.zip"
    "scene_mesh.zip"
)

# 3. Formulate the base authenticated URL
BASE_URL="https://egobody.ethz.ch/data/dataset"

echo -e "\nStarting download queue inside: $(pwd)\n"

# 4. Loop through the array and download each file
for file in "${files[@]}"; do
    echo "=========================================================="
    echo " Downloading: $file"
    echo "=========================================================="
    
    # '-c' ensures that if your connection drops, it resumes where it left off 
    # instead of starting the multi-gigabyte download completely over.
    wget --user=${username} --password=${password} -c "${BASE_URL}/${file}"
    
    # Check if the last command executed successfully
    if [ $? -eq 0 ]; then
        echo -e "✓ Successfully downloaded: $file\n"
    else
        echo -e "✗ Failed to download: $file. Please check the filename or your credentials.\n"
    fi
done

echo "All listed downloads have been processed!"

# 5. Automatically Unzip Downloaded Files
echo -e "\n=========================================================="
echo " Starting extraction of zip files..."
echo "=========================================================="

for zip_file in *.zip; do
    # If the file doesn't exist, skip it cleanly without errors
    [ -f "$zip_file" ] || continue

    echo "Extracting: $zip_file ..."
    unzip -q "$zip_file"
    
    if [ $? -eq 0 ]; then
        echo "✓ Successfully extracted: $zip_file"
    else
        echo "✗ Failed to extract: $zip_file"
    fi
done

echo -e "\nAll processes completed!"