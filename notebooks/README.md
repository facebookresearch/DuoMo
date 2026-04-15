# Experimental Notebooks

> **⚠️ Note for Internal Reviewers:**
> This directory contains jupyter notebooks used for data visualization, data preprocessing, and debugging during the research process.
>
> **Plan:** After the initial approval (in the private staging phase), I will clean, document, or remove these files before the final public release. They are included here to ensure the code snapshot is complete and reproducible.

## Purpose
These notebooks serve as a "scratchpad" for the project and are useful for:
1.  **Reproducing Visualizations:** Generating the qualitative plots and figures found in the paper.
2.  **Data Processing:** Preprocessing procedure for dataset annotations.
3.  **Debugging:** Step-by-step inference checks without running the full training pipeline.

## Contents
* `data_preprocess.ipynb`: Preprocessing code for training and evaluation data.
* `data_preprocess2.ipynb`: Working progress to covert to scripts.
* `data.ipynb`: Debugging training dataloading. Some code to compute LOD mesh statistics
* `demo.ipynb`: Playground for demo. Debugging for `scripts/inference.py`
* `evaluation.ipynb`: Playground for evaluation.
* `vis_ego.ipynb`: Visualization code for EgoBody. Used to produce figures in the paper. 
* `vis_emdb.ipynb`: Visualization code for EMDB. Used to produce figures in the paper. 
* `visualization.ipynb`: Code to run specific examples for visualization. 