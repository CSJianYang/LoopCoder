# LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling

<p align="center">
  🤗 <a href="https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2">HuggingFace</a>
  &nbsp;|&nbsp; 📄 <a href="https://arxiv.org/abs/2606.18023">arXiv:2606.18023</a>
  &nbsp;|&nbsp; 🤖 <a href="https://modelscope.cn/models/Multilingual-Multimodal-NLP/LoopCoder-V2">ModelScope</a>
  &nbsp;|&nbsp; 🚀 <a href="https://github.com/yxing-bj/vllm">vLLM Fork</a>
</p>

> **TL;DR.** For Parallel Loop Transformers (PLT), *more looping is not better*. A 7B coder that loops just **once more than usual** (two passes total, `plt_num_loops=2`) lifts **SWE-bench Verified from 43.0 → 64.4**, while three or more loops *regress*. We explain this with a **gain–cost view** of looping and provide diagnostics for picking the loop count without brute-force sweeps.

<p align="center">
  <img src="../assets/overview.png" width="90%" alt="Only Loop Once: gain–cost trade-off in Parallel Loop Transformers">
</p>

## Overview

LoopCoder-v2 is a 7B instruction-tuned code model based on the **Parallel Loop Transformer (PLT)**, trained from scratch on **18T tokens** of mixed text and code (1:1 ratio, 100+ programming languages) under matched training, instruction tuning, and evaluation protocols.

Sequential looping increases latency and KV-cache memory with loop count. **PLT** alleviates this with two mechanisms:

- **CLP** — *cross-loop position offsets*, which break sequential inter-loop dependencies and enable parallel loop execution.
- **G-SWA** — *shared-KV gated sliding-window attention*, which keeps the KV-cache footprint nearly constant across loop counts.

Once cost is flattened, loop count becomes a design knob. Through a **gain–cost lens**, an extra loop refines latent representations (gain), while CLP introduces a roughly constant positional mismatch at each loop boundary (cost $\Omega^{(r)}$). Loop 2 delivers the main productive refinement; beyond two loops, updates diminish and oscillate while the CLP offset cost persists, causing performance to regress.

## Model Details

| Item | Value |
| :--- | :--- |
| Checkpoint | 🤗 [Multilingual-Multimodal-NLP/LoopCoder-V2](https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2) / 🤖 [ModelScope](https://modelscope.cn/models/Multilingual-Multimodal-NLP/LoopCoder-V2) |
| Architecture | `IQuestPLTCoderForCausalLM` |
| Parameters | ~7B |
| Hidden size | 5120 |
| Layers | 14 shared layers |
| Attention heads | 40 |
| KV heads | 8 |
| Head dimension | 128 |
| Intermediate size | 27648 |
| Activation | SwiGLU |
| Normalization | RMSNorm (`eps=1e-5`) |
| Position embedding | RoPE (`theta=500000`) |
| Vocabulary size | 76800 |
| Max position embeddings | 131072 (128K) |
| Precision | `bfloat16` |
| PLT loops (`plt_num_loops`) | 2 (recommended) |
| PLT window size (`plt_window_size`) | `[64, 0]` |

## Evaluation Summary

All LoopCoder-v2 variants use the same 7B shared-parameter setup and matched training, tuning, and evaluation protocols:

| Model (7B) | HumanEval+ | MultiPL-E | BigCodeBench | LiveCodeBench | SWE-bench Verified | Multi-SWE | Terminal-Bench | Terminal-Bench 2.0 | Mind2Web | BFCL V3 | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (1 loop, R=1) | 81.1 | 69.5 | 40.1 | 27.4 | 43.0 | 14.0 | 26.3 | 11.2 | 35.3 | 32.2 | 38.0 |
| **LoopCoder-v2 (2 loops, R=2)** ⭐ | **84.1** | **73.9** | **46.1** | **35.4** | **64.4** | **31.0** | **34.2** | **21.0** | 34.5 | **40.1** | **46.5** |
| LoopCoder-v2 (3 loops, R=3) | 75.0 | 69.8 | 43.3 | 28.6 | 27.6 | 11.0 | 30.0 | 12.2 | 35.1 | 36.3 | 36.9 |
| LoopCoder-v2 (4 loops, R=4) | 76.8 | 67.3 | 40.8 | 24.5 | 22.4 | 9.3 | 26.3 | 9.0 | **41.4** | 39.5 | 34.3 |

<p align="center">
  <img src="../assets/gain_cost_curve.png" width="70%" alt="Per-loop refinement gain collapses after loop 2 while CLP offset cost stays fixed">
</p>
<p align="center"><i>Blue: per-loop refinement gain — collapses after loop 2. Red: CLP offset cost — roughly constant. Loop 2 is the optimal balance point.</i></p>

## Inference with vLLM

This checkpoint uses the custom PLT model architecture (`IQuestPLTCoderForCausalLM`). For vLLM inference, install vLLM from [yxing-bj/vllm](https://github.com/yxing-bj/vllm) and use `transformers==4.57.1`:

```bash
git clone https://github.com/yxing-bj/vllm.git
cd vllm
pip install -e .
pip install transformers==4.57.1
```

Then start the OpenAI-compatible vLLM server:

```bash
MODEL="Multilingual-Multimodal-NLP/LoopCoder-V2"

vllm serve $MODEL --port 8080 \
    --max-num-batched-tokens 8192 --max-num-seqs 512 -tp 1 -dp 1 --trust-remote-code \
    --cudagraph-capture-sizes 1 2 4 8 12 16 24 32
```

Or run the provided helper script:

```bash
bash serve_vllm.sh Multilingual-Multimodal-NLP/LoopCoder-V2
```

### Querying the Server

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Multilingual-Multimodal-NLP/LoopCoder-V2",
    messages=[
        {"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}
    ],
    temperature=0.6,
    top_p=0.95,
    extra_body={"top_k": 20},
    max_tokens=2048,
)
print(response.choices[0].message.content)
```

> Recommended default sampling parameters (from `generation_config.json`): `temperature=0.6`, `top_p=0.95`, `top_k=20`.

## Training Data

LoopCoder-v2 was trained from scratch on an internal deduplicated mixture of text and code totaling **18T tokens**, balanced at a 1:1 text-to-code token ratio across 100+ programming languages (largest shares: Java, Python, JavaScript, Markdown, TypeScript, C, C++, PHP, C#, and HTML).

## Limitations

LoopCoder-v2 can produce incorrect, insecure, or incomplete code and should not be used without review in production systems. The released model is optimized for coding and tool-use workloads; performance on unrelated open-domain tasks may vary. Increasing PLT loops beyond `plt_num_loops=2` degrades performance, so the two-loop checkpoint is the recommended configuration.

## Citation

```bibtex
@misc{yang2026loopcoderv2loopefficienttesttime,
      title={LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling}, 
      author={Jian Yang and Shawn Guo and Wei Zhang and Tianyu Zheng and Yaxin Du and Haau-Sing Li and Jiajun Wu and Yue Song and Yan Xing and Qingsong Cai and Zelong Huang and Chuan Hao and Ran Tao and Xianglong Liu and Wayne Xin Zhao and Mingjie Tang and Weifeng Lv and Ming Zhou and Bryan Dai},
      year={2026},
      eprint={2606.18023},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2606.18023}, 
}
```
