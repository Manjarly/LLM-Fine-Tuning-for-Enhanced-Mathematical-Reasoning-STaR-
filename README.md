# LLM Fine-Tuning for Mathematical Reasoning using STaR

This repository contains the code for benchmarking different fine-tuning strategies on the `meta-llama/Llama-3.2-3B-Instruct` model to enhance its mathematical reasoning capabilities. The core of this project is the implementation of a Self-Taught Reasoner (STaR) pipeline, which is compared against Zero-Shot Chain-of-Thought (CoT) and standard fine-tuning (Vanilla-SFT) baselines on the `openai/gsm8k` dataset.

The entire experiment is documented and implemented in the `small_project_1.ipynb` notebook.

## 🚀 Project Overview

The goal of this project is to improve the step-by-step reasoning abilities of a Large Language Model (LLM) for solving grade-school math problems. We explore three different methods:

1.  **Zero-Shot CoT (Baseline):** Evaluating the base model's reasoning ability using a simple "Let's think step by step" prompt.
2.  **Vanilla SFT (Baseline):** Standard Supervised Fine-Tuning (SFT) on the existing dataset.
3.  **STaR SFT (Experimental):** Fine-tuning on a new, autonomously generated dataset created using the Self-Taught Reasoner (STaR) method.

A key challenge in fine-tuning is the high computational cost. This project demonstrates how to fine-tune a 3-billion parameter model on a single GPU by leveraging 4-bit quantization using `bitsandbytes`.

## 🛠️ Key Technologies
* **Model:** `meta-llama/Llama-3.2-3B-Instruct`
* **Dataset:** `openai/gsm8k`
* **Frameworks:** Hugging Face `transformers`, `datasets`, `accelerate`
* **Libraries:** PyTorch, `bitsandbytes` (for 4-bit quantization)

## 🔧 Methodology

The experiment is conducted in three distinct phases, as detailed in the notebook:

### Phase 1: Zero-Shot CoT Baseline
The unmodified `meta-llama/Llama-3.2-3B-Instruct` model is evaluated on the `gsm8k` test set. A Chain-of-Thought prompt is used to elicit step-by-step reasoning.

### Phase 2: Vanilla SFT Baseline
The base model is fine-tuned directly on the `train` split of the `gsm8k` dataset. This serves as our second baseline to see the effect of standard fine-tuning.

### Phase 3: STaR (Self-Taught Reasoner) SFT
This is the core experimental phase:
1.  **Bootstrapping:** The base model generates a rationale for a problem from the training set.
2.  **Verification & Refinement:**
    * If the model's generated answer is correct, the rationale is kept.
    * If the answer is incorrect, the model is prompted *again* with the correct answer and asked to generate a step-by-step rationale that leads to it.
3.  **STaR Training:** A *new* base model is fine-tuned on this autonomously generated, higher-quality dataset.

### ⚡ Performance Optimization
To make fine-tuning a 3B-parameter model feasible, 4-bit quantization is used via the `BitsAndBytesConfig`. This loads the model in 4-bit precision with a `bfloat16` compute dtype, significantly reducing memory overhead.

## 📊 Preliminary Results

The notebook provides a clear performance comparison between the baseline methods.

| Method | Accuracy (%) |
| :--- | :--- |
| Zero-Shot CoT (Baseline) | 47.56% |
| Vanilla SFT (Baseline) | 44.00% |
| STaR SFT | *(See notebook output for final result)* |

### Analysis
Interestingly, the Vanilla-SFT model showed a *decrease* in performance compared to the zero-shot baseline. This suggests that naive fine-tuning on the raw dataset may not be optimal and could lead to overfitting. The STaR pipeline was implemented to address this by attempting to create a more robust and accurate dataset of rationales for training.

## ⚙️ Installation & Usage

### 1. Installation
Install the required libraries:
```bash
pip install -U transformers datasets accelerate bitsandbytes scikit-learn
```


### 2. Hugging Face Authentication
You will need a Hugging Face account and an access token to download the Llama 3.2 model. Run the following in the notebook to log in:
```python
from huggingface_hub import notebook_login
notebook_login()
```


### 3. Running the Experiment
The entire pipeline is contained in the `small_project_1.ipynb` notebook. You can run the cells sequentially to:
1.  Load the base model and dataset.
2.  Run the Phase 1 (Zero-Shot) evaluation.
3.  Run the Phase 2 (Vanilla SFT) training and evaluation.
4.  Run the Phase 3 (STaR) data bootstrapping, training, and final evaluation.
