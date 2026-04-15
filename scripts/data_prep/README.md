# Scripts for Data Preprocessing

> **⚠️ Note for Internal Reviewers:**
> This directory contains scripts for data preprocessing, necessary for reproducing our benchmark numbers. Inside `older` are scripts that process datasets for training features (dense keypoints, image features, etc). We will make them into nicer scripts to help support training. 
>
> **Plan:** After the initial approval (in the private staging phase), I will clean, document, or remove these files before the final public release. They are included here to ensure the code snapshot is complete and reproducible.

## EMDB
For EMDB, we provide precomputed features from our methods, includeing dense 2D keypoints, image features and camera trajectory, under `/data/processed/emdb_features`. You still need to download the original data for evaluation, as we don't redistribute the original annotations. Once downloaded, run the following command to proess the annotations. The annotations will be added into our files. 
```Bash
python scripts/data_prep/process_emdb.py --dataset_dir your_emdb_dir
```

## EgoBody
For EgoBody, we provide precomputed features from our methods under `/data/processed/egobody_features`. You still need to download the original data for evaluation, as we don't redistribute the original annotations. Once downloaded, run the following command to proess the annotations. The annotations will be added into our files.
```Bash
python scripts/data_prep/process_egobody.py --dataset_dir your_egobody_dir
```

## RICH
For RICH, similary we provide precomputed features from our methods under `/data/processed/rich_features`. For evaluation, we used `rich_test_labels.pt` provided by GVHMR. Please download that, and place it under `/data/processed/rich_features`. The evaluation will then run smoothly. 


## AMASS (training only)
We use the AMASS labels provided by GVHMR, but you precompute the LOD6 mesh for training efficiency. The following scripts will use the labels and precompute and save LOD6 mesh.
```Bash
python scripts/data_prep/process_amass.py
```