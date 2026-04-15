#!/bin/bash

# REPLACE THIS with your actual public URL where the files are hosted
BASE_URL=""

# Define destination paths
CHECKPOINT_DIR="data/checkpoints"
PROCESSED_DIR="data/processed"

download_and_extract() {
    local filename=$1
    local dest_dir=$2
    local url="${BASE_URL}/${filename}"
    
    # Check if the destination folder roughly exists (assuming tarball name matches folder name)
    # Removing .tar.gz to guess the folder name, e.g., model_1.tar.gz -> model_1
    local folder_name="${filename%.tar.gz}"
    
    if [ -d "${dest_dir}/${folder_name}" ]; then
        echo "[INFO] ${dest_dir}/${folder_name} already exists. Skipping..."
        return
    fi

    echo "[INFO] Downloading ${filename}..."
    
    # Download logic (supports both wget and curl)
    if command -v wget >/dev/null 2>&1; then
        wget -q --show-progress -O "${filename}" "${url}"
    elif command -v curl >/dev/null 2>&1; then
        curl -L -o "${filename}" "${url}"
    else
        echo "[ERROR] Neither wget nor curl found. Please install one."
        exit 1
    fi

    echo "[INFO] Extracting to ${dest_dir}..."
    # -x: extract, -z: gzip, -f: file, -C: change directory before extracting
    tar -xzf "${filename}" -C "${dest_dir}"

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
download_and_extract "model_1.tar.gz" "${CHECKPOINT_DIR}"
download_and_extract "model_2.tar.gz" "${CHECKPOINT_DIR}"

# Download Data -> data/processed/
download_and_extract "data_1.tar.gz" "${PROCESSED_DIR}"
download_and_extract "data_2.tar.gz" "${PROCESSED_DIR}"

echo "All downloads finished successfully."

# --- Download third-party checkpoints ---
mkdir -p data/third_party
gdown --folder -O ./data/third_party/ https://drive.google.com/drive/folders/1EQ7arZz135T-WpxkS_K1R_hjZp3prh-y?usp=share_link
gdown --folder -O ./data/third_party/ https://drive.google.com/drive/folders/1OKhTdL1QVFH3f4hbIEa7jLANx4azuPi1?usp=sharing
gdown --fuzzy -O ./data/third_party/camcalib_sa_biased_l2.ckpt https://drive.google.com/file/d/1t4tO0OM5s8XDvAzPW-5HaOkQuV3dHBdO/view?usp=sharing
gdown --fuzzy -O ./data/third_party/vitpose-h-coco_25.pth https://drive.google.com/file/d/1ZprPoNXe_f9a9flr0RhS3XCJBfqhFSeE/view?usp=sharing

