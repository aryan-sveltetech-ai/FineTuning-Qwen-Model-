# Instruction fine-tuning Qwen2.5-0.5B with LoRA

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face PEFT](https://img.shields.io/badge/Hugging_Face-PEFT-FFD21E?logo=huggingface)
![Kaggle GPU](https://img.shields.io/badge/Kaggle-GPU-087EA4?logo=kaggle&logoColor=white)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![Kaggle](https://img.shields.io/badge/Kaggle_GPU-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![CUDA](https://img.shields.io/badge/NVIDIA_CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)

[![Model](https://img.shields.io/badge/Model-Qwen2.5--0.5B-6366F1?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-0.5B)
[![Dataset](https://img.shields.io/badge/Dataset-Databricks_Dolly_15K-FF3621?style=flat-square&logo=databricks&logoColor=white)](https://huggingface.co/datasets/databricks/databricks-dolly-15k)
![Transformers](https://img.shields.io/badge/Transformers-Hugging_Face-FFD21E?style=flat-square)
![PEFT](https://img.shields.io/badge/Framework-PEFT-8B5CF6?style=flat-square)
![LoRA](https://img.shields.io/badge/Fine_Tuning-LoRA-009688?style=flat-square)
![SFT](https://img.shields.io/badge/Training-SFT-2563EB?style=flat-square)

![Parameters](https://img.shields.io/badge/Base_Parameters-494M-334155?style=flat-square)
![Trainable](https://img.shields.io/badge/Trainable_Parameters-540.7K-16A34A?style=flat-square)
![Efficiency](https://img.shields.io/badge/Trainable-0.1093%25-059669?style=flat-square)
![Rank](https://img.shields.io/badge/LoRA_Rank-8-7C3AED?style=flat-square)
![Epochs](https://img.shields.io/badge/Epochs-3-D97706?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-success?style=flat-square)
<!-- ![LoRA rank 8](https://img.shields.io/badge/LoRA-Rank_8-6366F1) -->

· Supervised Instruction fine-tuning · Databricks Dolly 15K · Qwen2.5-0.5B

---

### Content
- [Understanding Data](#Understanding-Data) 
- [Evaluation Metrics](#Comparing-Evaluation-Metrics-Test-results)  
- [Results](#test-results) 
- [where the model struggled](#where-the-model-struggled) 
- [Data preparation](#data-preparation) 
- [Training](#training-and-checkpoint-selection) 
- [Key Observations](#Key-Observations)  
- [Loss Metrics](#Information-about-Loss-metrics)
- [Testing on Custom Data](#Testing-on-Custom-Data)

---

## Introduction

- Can a small language model learn to follow instructions more reliably if we update only a fraction of its weights? 
- This experiment used **Low-Rank Adaptation (LoRA)** to fine-tune the base version of [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) on human-written instructions from [Databricks Dolly 15K](https://huggingface.co/datasets/databricks/databricks-dolly-15k).

LoRA kept all 494,032,768 original parameters frozen of base Model and trained 540,672 additional parameters (i.e 0.1093% of Total Parameters) in the attention layers. The same model could then answer each test prompt with the adapter switched off or on.

#### Summarizing Overall Results

> [!IMPORTANT]
> **The adapter reduced test loss by 4.00% and raised ROUGE-L from 0.2584 to 0.3006.** The model assigned higher probability to reference answers on average. A classification Test example below shows why better scores alone cannot establish more reliable instruction following.

---
### Understanding Data

The Databricks Dolly 15K dataset consists of 15,011 human-generated
instruction-response pairs distributed across eight task categories.

#### Dataset Preview
![Dataset Preview](https://github.com/user-attachments/assets/fb26bfc6-42de-46f7-9ab9-a08832215c76)


#### Input Column Description

| Column | Description |
|--------|-------------|
| `instruction` | The task or question provided to the model. |
| `context` | Optional additional information required to complete the instruction. |
| `response` | The expected output used for supervised fine-tuning. |
| `category` | The type of task, such as classification, summarization or question answering. |

#### Check category distribution
- which is divided into 8 categories, these are

| Category | Meaning |
|---|---|
| `open_qa` | Answer general knowledge questions |
| `closed_qa` | Answer using provided context |
| `classification` | Classify given information |
| `summarization` | Summarize text |
| `information_extraction` | Extract specific information |
| `brainstorming` | Generate ideas |
| `creative_writing` | Generate creative content |
| `general_qa` | Answer general questions and requests |

---
## Comparing Evaluation Metrics Test results

- Tested with (Side by Side)
  1. Base Model (Qwen Model)
  2. Lora Model (LoRa of Qwen Model)

- Both runs used the same Inputs and greedy decoding with a limit of 100 new tokens per answer. 
- The fine-tuned run used the adapter saved after epoch 1 (the best model having the least Validation Loss among 3 Epochs)

| Metric | Base model (Qwen2.5-0.5B ) | With LoRA | Relative improvement |
| :--- | ---: | ---: | ---: |
| Test loss ↓ | 2.0323 | **1.9510** | −4.00% |
| Perplexity ↓ | 7.6318 | **7.0356** | −7.81% |
| ROUGE-1 F1 ↑ | 0.3390 | **0.3635** | +7.23% |
| ROUGE-2 F1 ↑ | 0.1528 | **0.1745** | +14.20% |
| ROUGE-L F1 ↑ | 0.2584 | **0.3006** | +16.33% |

> [!NOTE]
> Arrows indicate the preferred direction.

---
#### **How to read the scores**

- **Test loss** measures how well the model predicted each reference token given the prompt and the correct response so far. 
- **Perplexity** tell How m.
- **ROUGE** compares the generated answer with the reference.         
  - ROUGE-1 measures shared words, 
  - ROUGE-2 measures shared word pairs, and 
  - ROUGE-L measures words in a shared sequence. The table reports mean F1 scores across examples.

---
## Where the model struggled

**Test instruction**

> Classify each of these as ground transportation or aviation transportation: airplane, truck, bicycle, unicycle, jet, wagon, helicopter.

| | Ground transportation | Aviation transportation |
| :--- | :--- | :--- |
| Expected groups | Truck, bicycle, unicycle, wagon | Airplane, jet, helicopter |
| Base model, regrouped | **Airplane**, truck, bicycle, unicycle, wagon | Jet, helicopter |

**Fine-tuned response**

> Airplane, bicycle, unicycle, jet, wagon, helicopter

The base model classified six of seven items correctly. The fine-tuned model omitted the truck and gave no category labels. It repeated words from the reference, so it could still earn word-overlap credit without completing the task.

This example reveals a failure that the aggregate scores can miss. It leaves open how often this happens across the classification subset.

---
## Data preparation and Preprocessing

Dolly contains **15,011 examples** across eight categories, including question answering, classification, summarization and creative writing Tasks. Of these, 10,544 had an empty context field. Those rows remained eligible because many instructions stand on their own.

| Stage | Decision |
| :--- | :--- |
| Clean | Trim surrounding whitespace and keep one answer per unique formatted prompt to prevent exact prompt overlap across splits. |
| Sample | Select 2,000 examples using category-stratified sampling. |
| Train-Test Split | Allocate 1,600 examples to training, 200 to validation and 200 to testing before length filtering. |
| Filter | Exclude sequences over 512 tokens from each split to avoid cutting off answers. This removed 103 training rows, leaving **1,497 training examples**. |
| Batch | Pad each batch to its longest sequence. Mask prompt and padding labels with `-100` so only the answer and end token contribute to the loss. |

The results cover examples that fit the 512-token limit. Longer tasks and responses may behave differently.

<details>
<summary><strong>View the training prompt format</strong></summary>

```text
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{context}

### Response:
{response}
```

The input section appears only when context is available. At inference time, the prompt ends immediately after the response heading.

</details>

---

## Training and checkpoint selection

The experiment ran in a **Kaggle Notebook on a CUDA GPU**. A manual PyTorch training loop used Hugging Face Transformers for the model and tokenizer, PEFT for LoRA, and AdamW for optimization.

| Configuration | Value |
| :--- | :--- |
| Trainable parameters | 540,672 of 494,573,440 total with LoRA (0.1093%) |
| Attention projections | Query and value (`q_proj`, `v_proj`) |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| Learning rate / weight decay | 0.0002 / 0.01 |
| Batch size | 2 examples × 4 accumulation steps, typically 8 examples per update |
| Precision | FP32 weights with FP16 mixed precision and gradient scaling |
| Gradient clipping | Maximum norm of 1.0 |
| Checkpoint rule | Save the adapter whenever validation loss reaches a new minimum |

---

### Information about Loss metrics

#### Training and Validation Loss

The following graph illustrates the training and validation loss
across three epochs compared with the baseline validation loss.

![Losses Preview](https://github.com/user-attachments/assets/31948630-4b82-4f97-acf4-80d206f328f3)

#### Key Observations

- Training loss consistently decreased across all three epochs.
- Validation loss improved from 2.1944 to 2.1136 during the first epoch.
- A slight increase in validation loss after the first epoch indicated
  potential overfitting.
- The best-performing LoRA adapter was saved at Epoch 1.


| Checkpoint | Training loss | Validation loss |
| :--- | ---: | ---: |
| Base model | — | 2.1944 |
| **Epoch 1 · selected** | 2.0109 | **2.1136** |
| Epoch 2 | 1.9776 | 2.1156 |
| Epoch 3 | 1.9489 | 2.1260 |

Training loss continued to fall after epoch 1 while validation loss rose slightly. This divergence suggests early overfitting. The lowest validation loss determined which adapter was used for the final test comparison.

---

### Testing on Custom Data


---
