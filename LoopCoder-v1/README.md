# LoopCoder-v1: Scaling Code Intelligence via Looped Language Models

<p align="center">
  📄 <a href="https://aclanthology.org/2026.findings-acl.796/">ACL 2026 Findings</a>
  &nbsp;|&nbsp; 🤗 <a href="https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct">40B-Loop-Instruct</a>
  &nbsp;|&nbsp; 🤗 <a href="https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking">40B-Loop-Thinking</a>
  &nbsp;|&nbsp; 🚀 <a href="https://github.com/vllm-project/vllm/pull/31575">vLLM PR #31575</a>
</p>

> **TL;DR.** **LoopCoder** (40B-A80B) is the first large-scale looped Transformer for code, pre-trained on **12T+ tokens** with **dense-to-loop initialization** and **gated global–local attention** across two recurrent iterations. Released openly as `IQuest-Coder-V1-40B-Loop-Instruct` and `IQuest-Coder-V1-40B-Loop-Thinking`, it reaches **76.2% on SWE-bench Verified**, **49.9% on BigCodeBench**, and **81.1% on LiveCodeBench v6**.

## Overview

While standard LLMs scale algorithmic reasoning by stacking more unique parameters, **LoopCoder-v1** introduces a recurrent inductive bias over depth that aligns naturally with iterative and recursive programming logic:

- **Shared-Weight Recurrence (40B-A80B):** 80 shared Transformer layers executed for **2 recurrent iterations** (`loop_num=2`), expanding effective computational depth while preserving a 40B parameter footprint.
- **Gated Global–Local Attention:** In the second iteration, queries combine global attention over the first-iteration KV states with causal local attention within the second iteration via a learnable query-conditioned gate.
- **Dense-to-Loop Initialization:** Stabilizes backpropagation through time (BPTT) at scale by folding a pre-trained dense checkpoint to initialize the recurrent block, followed by looped pre-training, 600B-token staged mid-training (32K → 128K), and bifurcated post-training.
- **Dual Specialization Paths:**
  - **Instruct (`IQuest-Coder-V1-40B-Loop-Instruct`):** Optimized for general coding assistance, software engineering, and instruction following (`loop_window_size=64`).
  - **Thinking (`IQuest-Coder-V1-40B-Loop-Thinking`):** Combines architectural recurrence with explicit reasoning trajectories trained via RL (`loop_window_size=8192`).

## Model Checkpoints & Architecture

| Model | Parameters (Active) | Shared Layers | Iterations (`loop_num`) | Window Size | Context Length | HuggingFace |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LoopCoder-40B-Instruct** | 40B (80B) | 80 | 2 | 64 | 128K | 🤗 [IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct) |
| **LoopCoder-40B-Thinking** | 40B (80B) | 80 | 2 | 8192 | 128K | 🤗 [IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking) |

**Shared Architecture Specs (`IQuestLoopCoderForCausalLM`):**
- Hidden size: `5120`, Intermediate size: `27648` (SwiGLU)
- Attention: GQA with `40` query heads / `8` KV heads (`head_dim=128`)
- Position embedding: RoPE (`theta=500000`), native `131,072` (128K) context length
- Vocabulary size: `76,800`, RMSNorm (`eps=1e-5`), `bfloat16`

## Evaluation Results

Results reported in *LoopCoder: Scaling Code Intelligence via Looped Language Models* (Findings of ACL 2026):

### Agentic Coding, Tool Use, Editing & Text-to-SQL (Table 3)

| Model | Terminal-Bench | Terminal-Bench 2.0 | SWE-bench Verified | Mind2Web | BFCL V3 | Aider-Polyglot Diff P@2 | Mercury Beyond@1 | Bird-SQL | Spider |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DenseCoder-40B-Instruct | 48.2 | 25.0 | 72.4 | 61.5 | 70.9 | 62.4 | 81.2 | 65.4 | 80.0 |
| **LoopCoder-40B-Instruct** | **51.3** | **33.0** | **76.2** | **62.5** | **73.9** | **68.9** | **82.2** | **69.9** | **84.0** |

### Code Generation & Code Reasoning (Tables 5 & 6)

| Model | HumanEval (+) | MBPP (+) | BigCodeBench Full / Hard | FullStackBench | CruxEval I-CoT / O-CoT | LiveCodeBench v5 / v6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DenseCoder-40B-Instruct | 94.2 (88.4) | 89.4 (74.2) | 44.9 / 25.7 | 62.3 | 89.2 / 81.3 | 44.2 / 43.5 |
| **LoopCoder-40B-Instruct** | **97.6 (91.5)** | **92.9 (77.2)** | **49.9 / 27.7** | **68.3** | 91.1 / 85.5 | 48.6 / 48.5 |
| **LoopCoder-40B-Thinking** | — | — | — | — | **98.5 / 99.4** | **86.2 / 81.1** |

## Inference with vLLM

`IQuestLoopCoderForCausalLM` is natively supported in upstream vLLM (see [vllm-project/vllm#31575](https://github.com/vllm-project/vllm/pull/31575)).

### Instruct Variant

> **Note:** Do **not** enable `--reasoning-parser` for Instruct models. For tool use, use `--tool-parser qwen3`.

```bash
vllm serve IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct \
    --tensor-parallel-size 8 \
    --tool-parser qwen3 \
    --trust-remote-code
```

### Thinking Variant

For Thinking models with reasoning and tool-calling support:

```bash
vllm serve IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking \
    --tensor-parallel-size 8 \
    --reasoning-parser qwen3 \
    --tool-parser qwen3_coder \
    --trust-remote-code
```

Or run the provided helper script:

```bash
# Instruct (default)
bash serve_vllm.sh instruct

# Thinking
bash serve_vllm.sh thinking
```

## Inference with Transformers

LoopCoder-v1 checkpoints include custom modeling code via Hugging Face `auto_map` (`transformers>=4.52.4`, recommended `transformers==4.56.0`):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)

messages = [
    {"role": "user", "content": "Write a Python function to calculate the Fibonacci sequence using dynamic programming."}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=8192,
    temperature=0.6,
    top_p=0.85,
    top_k=20,
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):]
print(tokenizer.decode(output_ids, skip_special_tokens=True))
```

### Recommended Sampling Parameters

| Variant | Temperature | Top-p | Top-k |
| :--- | :---: | :---: | :---: |
| `IQuest-Coder-V1-40B-Loop-Instruct` | 0.6 | 0.85 | 20 |
| `IQuest-Coder-V1-40B-Loop-Thinking` | 1.0 | 0.95 | 20 |

## Citation

```bibtex
@inproceedings{yang-etal-2026-loopcoder,
    title = "{L}oop{C}oder: Scaling Code Intelligence via Looped Language Models",
    author = "Yang, Jian  and
      Zhang, Wei  and
      Guo, Shuyue  and
      LI, Yizhi  and
      Chai, Linzheng  and
      Ye, Zhengmao  and
      Liu, Shukai  and
      Song, Yuyang  and
      Wu, Jiajun  and
      Liu, Che  and
      Zheng, Tianyu  and
      Wu, Siwei  and
      L, Leo  and
      Ma, Xudong  and
      Hao, Chuan  and
      Tao, Ran  and
      Xing, Yan  and
      Wang, Jianzhou  and
      Tang, Mingjie  and
      Liu, Aishan  and
      Li, Zhoujun  and
      Liu, Xianglong  and
      Lv, Weifeng  and
      Dai, Bryan",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.796/",
    doi = "10.18653/v1/2026.findings-acl.796",
    pages = "16209--16223",
    ISBN = "979-8-89176-395-1"
}
```
