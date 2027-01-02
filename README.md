# Rethinking Popularity Bias in Collaborative Filtering via Analytical Vector Decomposition

![SIGKDD 2026 Status](https://img.shields.io/badge/SIGKDD%202026-Accepted-success)

This repository contains the official source code for the paper **"Rethinking Popularity Bias in Collaborative Filtering via Analytical Vector Decomposition"**, which has been accepted by **SIGKDD 2026**(First Cycle).

**Authors:**
Lingfeng Liu¹, Yixin Song¹, Dazhong Shen², Bing Yin³, Hao Li³, Yanyong Zhang¹, Chao Wang¹*

*¹School of Artificial Intelligence and Data Science, University of Science and Technology of China (USTC)*

*²College of Computer Science and Technology, Nanjing University of Aeronautics and Astronautics (NUAA)*

*³iFLYTEK Research*

*(*Corresponding Author)*

---

Our work proposes **<u>D</u>irectional <u>D</u>ecomposition and <u>C</u>orrection (DDC)**, a novel fine-tuning framework to mitigate popularity bias.

## Framework Overview

![Framework](assets/framework.png)

## Repository Structure

Here is a breakdown of the key files and directories in this project:

```text

ddc/
├── assets/
│   ├── framework.pdf               # Main framework illustration from the paper.
│   └── framework.png               # PNG version of the framework illustration.
├── e_pop_saved/                    # Generated popularity directions.
│   └── tmall/                      # Example Tmall vector in the MF format.
├── get_e_pop.ipynb                 # Jupyter notebook to extract the e_pop vector.
├── mf.py                           # Script to train the baseline MF model.
├── mfddc.py                        # Script to finetune the MF model with our DDC method.
├── lightgcn.py                     # Script to train the baseline LightGCN model.
└── lightgcnddc.py                  # Script to finetune the LightGCN model with our DDC method.

```

- **`assets/`**: Contains visual assets used in the paper.
- **`e_pop_saved/`**: Stores the direction vectors generated for each dataset.
- **`get_e_pop.ipynb`**: Computes the popularity direction from a trained model using Eq. (4) in Section 3.1.
- **`mf.py` / `lightgcn.py`**: The scripts for training the baseline models (MF and LightGCN).
- **`mfddc.py` / `lightgcnddc.py`**: The main scripts for fine-tuning pre-trained models with our proposed DDC method.


## Installation

You can set up the required environment using Conda.
> This project is implemented based on the open-source recommendation library **[RecBole](https://github.com/RUCAIBox/RecBole)**.

1. **Create and activate a new Conda environment:**

    ```bash
    conda create --name ddc python==3.9
    conda activate ddc
    ```

2. **Install the necessary packages:**

    ```bash
    pip install recbole==1.2.1
    pip install torch==2.1.0
    pip install numpy==1.26.0 pandas==2.2.2 scipy==1.12.0
    ```

## How to Reproduce Results

To reproduce the results from our paper, please follow these three sequential steps. We use the **Tmall** dataset as the primary example.

### Step 1: Train the Base Model

First, train the base model (MF or LightGCN). This script will generate the necessary pre-trained model checkpoint (`.pth` file). The `--dataset_id` argument specifies the dataset (0: Amazon, 1: Yelp, 2: Tmall).

```bash
# Example for Tmall dataset using MF
python mf.py -g 0 -d 2

# Example for Tmall dataset using LightGCN
python lightgcn.py -g 0 -d 2
```

This will train the model and save a checkpoint file inside the `./saved/` directory. **Take note of the full path to this new `.pth` file**, as it is required for subsequent steps.

### Step 2: Extract the Popularity Direction (`e_pop`)

Generate a direction for the checkpoint from Step 1. The notebook ranks items by the number of distinct users who interacted with them in the training split. By default, it takes the top and bottom 5% of items, subtracts the tail centroid from the head centroid, and normalizes the difference to unit length.

> The bundled Tmall JSON is an example of the MF file format. Run this step for your own checkpoint, including for Tmall.

1.  Open the Jupyter Notebook `get_e_pop.ipynb`.

2.  Locate the cell containing the `MODEL_FILE` variable:

    ```python
    # ddc/get_e_pop.ipynb

    MODEL_FILE = './saved/path_to_your_tmall_model.pth'
    ```

3.  **Update this variable** with the path to the checkpoint file generated in Step 1.

4.  Execute all cells in the notebook. This will generate a new `.json` file containing the `e_pop` vector in the corresponding dataset folder inside `./e_pop_saved/` (e.g., `./e_pop_saved/tmall/`). **Take note of the path to this new `.json` file.**

### Step 3: Fine-tune with DDC

Finally, fine-tune the model using the artifacts from the previous steps.

1.  Open the script `mfddc.py` (or `lightgcnddc.py`).

2.  Locate and **update the `DEFAULT_MODEL_FILE` and `DEFAULT_REP_DIRECTION_FILE` lists** with the full paths to the `.pth` and `.json` files.

    ```python
    # ddc/mfddc.py or ddc/lightgcnddc.py

    # Example for Tmall (index 2)
    DEFAULT_MODEL_FILE = [
        './saved/path_to_your_amazon_model.pth',      # amazon
        './saved/path_to_your_yelp_model.pth',        # yelp
        './saved/path_from_step_1.pth',               # tmall (UPDATE THIS)
    ]
    DEFAULT_REP_DIRECTION_FILE = [
        './e_pop_saved/amazon/your_amazon_direction.json', # amazon
        './e_pop_saved/yelp/your_yelp_direction.json',     # yelp
        './e_pop_saved/tmall/path_from_step_2.json',       # tmall (UPDATE THIS)
    ]
    ```

3.  Run the script with the desired hyperparameters.

    ```bash
    # Example for Tmall dataset
    python mfddc.py --gpu_id 0 --use_epre --epre_sort_mode 'y_uio' --epre_select_mode 'top' --epre_agg_mode 'mean' --epre_topk 0.3 --loss_combination 'b_a' --dataset_index 2
    ```

    This command fine-tunes the MF checkpoint using the direction from Step 2.

## Reproducibility Statement

Our work places a strong emphasis on reproducibility. The random seeds for all components (numpy, torch, and data splitting) have been fixed. Following the steps outlined above will produce results that are **identical** to those reported in our paper.

## Acknowledgement

This work was supported in part by the National Natural Science Foundation of China (Grant No. 62506348), the Natural Science Foundation of Anhui Province (Grant No. 2508085QF211), the CCF-1688 Yuanbao Cooperation Fund (Grant No. CCF-Alibaba2025005), China Postdoctoral Science Foundation (No. GZC20252740) and National Natural Science Foundation of China (No. 62406141).

## Citation

If you find this work helpful to your research, please kindly consider citing our paper.

```bibtex
@inproceedings{10.1145/3770854.3780295,
author = {Liu, Lingfeng and Song, Yixin and Shen, Dazhong and Yin, Bing and Li, Hao and Zhang, Yanyong and Wang, Chao},
title = {Rethinking Popularity Bias in Collaborative Filtering via Analytical Vector Decomposition},
year = {2026},
isbn = {9798400722585},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3770854.3780295},
doi = {10.1145/3770854.3780295},
booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
pages = {879–890},
numpages = {12},
keywords = {collaborative filtering, popularity bias, recommender system},
location = {Jeju Island, Republic of Korea},
series = {KDD '26}
}
```
