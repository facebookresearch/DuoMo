#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


# Tag release url
BASE_URL="https://github.com/facebookresearch/DuoMo/releases/download/v1"

# Define destination paths
CHECKPOINT_DIR="data/checkpoints"
PROCESSED_DIR="data/processed"

download_and_extract() {
    local filename=$1
    local dest_dir=$2
    local url="${BASE_URL}/${filename}"
    
    # Check if the destination folder roughly exists
    local folder_name="${filename%.tar.gz}"
    
    # NOTE: This assumes your tarball extracts a directory exactly matching $folder_name.
    if [ -d "${dest_dir}/${folder_name}" ]; then
        echo "[INFO] ${dest_dir}/${folder_name} already exists. Skipping..."
        return
    fi

    echo "[INFO] Downloading ${filename}..."
    
    # Download logic (supports both wget and curl)
    # Added error handling to catch 404s or connection drops
    if command -v wget >/dev/null 2>&1; then
        if ! wget -q --show-progress -O "${filename}" "${url}"; then
            echo "[ERROR] wget failed to download ${filename}. Check URL or network."
            rm -f "${filename}" # Clean up partial downloads
            exit 1
        fi
    elif command -v curl >/dev/null 2>&1; then
        # -f ensures curl fails on HTTP errors (like 404) instead of downloading the error page
        if ! curl -fL --progress-bar -o "${filename}" "${url}"; then
            echo "[ERROR] curl failed to download ${filename}. Check URL or network."
            rm -f "${filename}"
            exit 1
        fi
    else
        echo "[ERROR] Neither wget nor curl found. Please install one."
        exit 1
    fi

    echo "[INFO] Extracting to ${dest_dir}..."
    if ! tar -xzf "${filename}" -C "${dest_dir}"; then
        echo "[ERROR] Failed to extract ${filename}. The archive might be corrupted."
        exit 1
    fi

    echo "[INFO] Cleaning up archive..."
    rm "${filename}"
    
    echo "[SUCCESS] Ready: ${dest_dir}/${folder_name}"
    echo "------------------------------------------------"
}

# Create directories
echo "Creating directories..."
mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${PROCESSED_DIR}"

# Download Models -> data/checkpoints/
download_and_extract "converter.tar.gz" "${CHECKPOINT_DIR}"
download_and_extract "dense_kpt.tar.gz" "${CHECKPOINT_DIR}"
download_and_extract "duomo_cam.tar.gz" "${CHECKPOINT_DIR}"
download_and_extract "duomo_world.tar.gz" "${CHECKPOINT_DIR}"

# Download Data -> data/processed/
download_and_extract "emdb_features.tar.gz" "${PROCESSED_DIR}"
download_and_extract "rich_features.tar.gz" "${PROCESSED_DIR}"
download_and_extract "egobody_features.tar.gz" "${PROCESSED_DIR}"


# --- Download third-party checkpoints ---
echo "Downloading thirdparty checkpoints ..."
mkdir -p data/third_party
gdown --folder -O ./data/third_party/ https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link
gdown --folder -O ./data/third_party/ https://drive.google.com/drive/folders/1OKhTdL1QVFH3f4hbIEa7jLANx4azuPi1?usp=sharing
gdown -O ./data/third_party/camcalib_sa_biased_l2.ckpt https://drive.google.com/file/d/1t4tO0OM5s8XDvAzPW-5HaOkQuV3dHBdO/view?usp=sharing
gdown -O ./data/third_party/vitpose-h-multi-coco.pth https://drive.google.com/file/d/1TsOjizFY06LKNDrFbtISDN7w0nuLEcKb/view?usp=sharing

