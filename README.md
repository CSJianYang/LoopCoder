# LoopCoder: Looped Transformer Family for Code Intelligence

<p align="center">
  🤗 <a href="https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2">LoopCoder-v2 (HF)</a>
  &nbsp;|&nbsp; 📄 <a href="https://arxiv.org/abs/2606.18023">v2 Paper (arXiv)</a>
  &nbsp;|&nbsp; 🤖 <a href="https://modelscope.cn/models/Multilingual-Multimodal-NLP/LoopCoder-V2">ModelScope</a>
  &nbsp;|&nbsp; 📄 <a href="https://aclanthology.org/2026.findings-acl.796/">v1 Paper (ACL 2026 Findings)</a>
  &nbsp;|&nbsp; 🤗 <a href="https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct">LoopCoder-v1 (HF)</a>
</p>

Welcome to the official repository for the **LoopCoder** model family, covering both **[LoopCoder-v1](./LoopCoder-v1/)** (ACL 2026 Findings) and **[LoopCoder-v2](./LoopCoder-v2/)** (arXiv:2606.18023). LoopCoder scales code intelligence and test-time computation through weight-shared recurrent Transformer blocks rather than simply expanding unique parameter counts.

---

## Model Family Overview

| Version | Model | Architecture | Parameters | Shared Layers × Loops | Context | Weights | Paper / Docs |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **v2** | **LoopCoder-v2** ⭐ | `IQuestPLTCoderForCausalLM` (PLT) | 7B | 14 × 2 | 128K | 🤗 [LoopCoder-V2](https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2) · 🤖 [ModelScope](https://modelscope.cn/models/Multilingual-Multimodal-NLP/LoopCoder-V2) | 📄 [arXiv:2606.18023](https://arxiv.org/abs/2606.18023) · [Docs](./LoopCoder-v2/) |
| **v1** | **LoopCoder-40B-Instruct** | `IQuestLoopCoderForCausalLM` | 40B (A80B) | 80 × 2 | 128K | 🤗 [IQuest-Coder-V1-40B-Loop-Instruct](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct) | 📄 [ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.796/) · [Docs](./LoopCoder-v1/) |
| **v1** | **LoopCoder-40B-Thinking** | `IQuestLoopCoderForCausalLM` | 40B (A80B) | 80 × 2 | 128K | 🤗 [IQuest-Coder-V1-40B-Loop-Thinking](https://huggingface.co/IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking) | 📄 [ACL 2026 Findings](https://aclanthology.org/2026.findings-acl.796/) · [Docs](./LoopCoder-v1/) |

---

## LoopCoder-v2: Only Loop Once for Efficient Test-Time Computation Scaling

> **TL;DR.** For Parallel Loop Transformers (PLT), *more looping is not better*. A 7B coder that loops just **once more than usual** (two passes total, `plt_num_loops=2`) lifts **SWE-bench Verified from 43.0 → 64.4**, while three or more loops *regress*. We explain this with a **gain–cost view** of looping and provide diagnostics for picking the loop count without brute-force sweeps.

<p align="center">
  <img src="assets/overview.png" width="90%" alt="Only Loop Once: gain–cost trade-off in Parallel Loop Transformers">
</p>

### Overview & Key Findings

Looped Transformers scale latent computation by repeatedly applying a shared block, but sequential looping increases latency and KV-cache memory with loop count. **Parallel Loop Transformers (PLT)** alleviate this with two mechanisms:

- **CLP** — *cross-loop position offsets*, which break sequential inter-loop dependencies and enable parallel loop execution.
- **G-SWA** — *shared-KV gated sliding-window attention*, which keeps the cache footprint nearly constant across loop counts.

Instantiated as **LoopCoder-v2** (7B dense PLT trained from scratch on **18T tokens** of mixed text and code, 1:1 ratio, 100+ programming languages):

- **Two loops win broadly:** Improves over the non-looped baseline across code generation, code reasoning, agentic SWE, and tool-use benchmarks — e.g., **SWE-bench Verified 43.0 → 64.4**, **Multi-SWE 14.0 → 31.0**, **Terminal-Bench 2.0 11.2 → 21.0**, **BFCL V3 32.2 → 40.1**.
- **Punching above its weight:** At 64.4 on SWE-bench Verified, the 7B two-loop model surpasses **Qwen3-235B (45.2)** and approaches much larger open models like **Qwen3-Coder-480B (67.0)** and **Kimi-K2 (69.2)**.
- **Strongly non-monotonic:** Three or more loops *hurt* — SWE-bench Verified drops to **27.6 (R=3)** / **22.4 (R=4)** because refinement gain collapses after loop 2 while the CLP offset cost $\Omega^{(r)}$ remains roughly constant.

### Evaluation Summary (7B Loop-Count Sweep)

| Model (7B) | HumanEval+ | MultiPL-E | BigCodeBench | LiveCodeBench | SWE-bench Verified | Multi-SWE | Terminal-Bench | Terminal-Bench 2.0 | Mind2Web | BFCL V3 | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (1 loop, R=1) | 81.1 | 69.5 | 40.1 | 27.4 | 43.0 | 14.0 | 26.3 | 11.2 | 35.3 | 32.2 | 38.0 |
| **LoopCoder-v2 (2 loops, R=2)** ⭐ | **84.1** | **73.9** | **46.1** | **35.4** | **64.4** | **31.0** | **34.2** | **21.0** | 34.5 | **40.1** | **46.5** |
| LoopCoder-v2 (3 loops, R=3) | 75.0 | 69.8 | 43.3 | 28.6 | 27.6 | 11.0 | 30.0 | 12.2 | 35.1 | 36.3 | 36.9 |
| LoopCoder-v2 (4 loops, R=4) | 76.8 | 67.3 | 40.8 | 24.5 | 22.4 | 9.3 | 26.3 | 9.0 | **41.4** | 39.5 | 34.3 |

<p align="center">
  <img src="assets/gain_cost_curve.png" width="70%" alt="Per-loop refinement gain collapses after loop 2 while CLP offset cost stays fixed">
</p>
<p align="center"><i>Blue: per-loop refinement gain — collapses after loop 2. Red: CLP offset cost — roughly constant. Loop 2 is the optimal balance point.</i></p>

### Inference with vLLM (LoopCoder-v2)

> **Important:** LoopCoder-v2 uses the custom PLT architecture (`IQuestPLTCoderForCausalLM`). Please use vLLM from [`yxing-bj/vllm`](https://github.com/yxing-bj/vllm) with `transformers==4.57.1` (synchronized with the [HuggingFace model card](https://huggingface.co/Multilingual-Multimodal-NLP/LoopCoder-V2)).

1. **Install vLLM and Transformers:**

```bash
git clone https://github.com/yxing-bj/vllm.git
cd vllm
pip install -e .
pip install transformers==4.57.1
```

2. **Start the vLLM Server:**

```bash
MODEL="Multilingual-Multimodal-NLP/LoopCoder-V2"

vllm serve $MODEL --port 8080 \
    --max-num-batched-tokens 8192 --max-num-seqs 512 -tp 1 -dp 1 --trust-remote-code \
    --cudagraph-capture-sizes 1 2 4 8 12 16 24 32
```

3. **Query via OpenAI-Compatible API:**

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

For full architecture specs, training details, and helper scripts, see [`LoopCoder-v2/README.md`](./LoopCoder-v2/README.md).

---

## LoopCoder-v1: Scaling Code Intelligence via Looped Language Models

Published in *Findings of ACL 2026*, **LoopCoder-v1** (40B-A80B) is the first large-scale looped Transformer for code intelligence, pre-trained on **12T+ code and general tokens** and released openly as `IQuest-Coder-V1-40B-Loop-Instruct` and `IQuest-Coder-V1-40B-Loop-Thinking`.

### Highlights

- **40B-A80B Recurrent Architecture:** 80 shared Transformer layers unrolled for 2 iterations (`loop_num=2`), pairing global attention over first-iteration KV states with causal local attention via a learnable query-conditioned gate.
- **Dense-to-Loop Initialization:** Stabilizes large-scale BPTT by folding a pre-trained dense checkpoint into the recurrent block, followed by looped pre-training, 600B-token staged mid-training (32K → 128K), and dual-path post-training (Instruct & Thinking).
- **Strong Performance:** Consistently outperforms its matched 40B dense baseline across agentic coding, code generation, tool use, and reasoning benchmarks.

### Key Results (ACL 2026 Findings)

| Model | SWE-bench Verified | Terminal-Bench | Terminal-Bench 2.0 | BFCL V3 | HumanEval (+) | BigCodeBench Full | FullStackBench | CruxEval I / O | LiveCodeBench v6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DenseCoder-40B-Instruct | 72.4 | 48.2 | 25.0 | 70.9 | 94.2 (88.4) | 44.9 | 62.3 | 89.2 / 81.3 | 43.5 |
| **LoopCoder-40B-Instruct** | **76.2** | **51.3** | **33.0** | **73.9** | **97.6 (91.5)** | **49.9** | **68.3** | 91.1 / 85.5 | 48.5 |
| **LoopCoder-40B-Thinking** | — | — | — | — | — | — | — | **98.5 / 99.4** | **81.1** |

### Inference with vLLM (LoopCoder-v1)

`IQuestLoopCoderForCausalLM` is supported directly in upstream vLLM (see [vllm-project/vllm#31575](https://github.com/vllm-project/vllm/pull/31575)):

```bash
# LoopCoder-40B-Instruct (do NOT enable --reasoning-parser for Instruct)
vllm serve IQuestLab/IQuest-Coder-V1-40B-Loop-Instruct \
    --tensor-parallel-size 8 \
    --tool-parser qwen3 \
    --trust-remote-code

# LoopCoder-40B-Thinking (with reasoning and tool-calling support)
vllm serve IQuestLab/IQuest-Coder-V1-40B-Loop-Thinking \
    --tensor-parallel-size 8 \
    --reasoning-parser qwen3 \
    --tool-parser qwen3_coder \
    --trust-remote-code
```

For full benchmark tables, Transformers usage, sampling parameters, and helper scripts, see [`LoopCoder-v1/README.md`](./LoopCoder-v1/README.md).

---

## Repository Structure

```text
LoopCoder/
├── README.md                 # Overview of LoopCoder-v1 & LoopCoder-v2
├── LoopCoder-v1/
│   ├── README.md             # LoopCoder-v1 (ACL 2026 Findings) docs & results
│   └── serve_vllm.sh         # vLLM serving script for 40B-Loop Instruct/Thinking
├── LoopCoder-v2/
│   ├── README.md             # LoopCoder-v2 (arXiv:2606.18023) docs & results
│   └── serve_vllm.sh         # vLLM serving script (yxing-bj/vllm + transformers==4.57.1)
└── assets/
    ├── overview.png          # LoopCoder-v2 overview figure
    └── gain_cost_curve.png   # LoopCoder-v2 gain-cost trade-off figure
```

---

## Citation

If you find LoopCoder useful in your research, please cite the corresponding paper(s):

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
