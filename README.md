# EpiSelect: Episodic Memory-Based Selection for Long Video Moment Localization

> MLLM-based video localizers often miss subtle visual cues in long videos due to sparse sampling under context limits. **EpiSelect** bridges this gap by combining compact temporal proposals with progressive episodic memory construction and step-wise policy optimization—enabling fine-grained cross-candidate reasoning without densely encoding the entire video.

## Authors

Yisen Feng<sup>1</sup>, Haoyu Zhang<sup>1,2</sup>, Meng Liu<sup>3,&#42;</sup>, Qiaohui Chu<sup>1,2</sup>, Weili Guan<sup>4,5</sup>, and Liqiang Nie<sup>1,&#42;</sup>

<sup>1</sup> School of Computer Science and Technology, Harbin Institute of Technology (Shenzhen)<br>
<sup>2</sup> Pengcheng Laboratory<br>
<sup>3</sup> School of Software, Shandong University<br>
<sup>4</sup> School of Information Science and Technology, Harbin Institute of Technology (Shenzhen)<br>
<sup>5</sup> Shenzhen Loop Area Institute<br>
<sup>&#42;</sup> Corresponding authors: Meng Liu and Liqiang Nie

## Links

| Resource | Location |
| --- | --- |
| Paper | [arXiv:2612.07317](https://arxiv.org/abs/2612.07317) |
| Trained checkpoints | [iLearn-Lab/EpiSelect](https://huggingface.co/iLearn-Lab/EpiSelect) |
| Dataset videos | [TACoS (video ZIP)](https://datasets.d2.mpi-inf.mpg.de/tacos/videos.zip) and [Ego4D (official download guide)](https://ego4d-data.org/docs/start-here/) |

## Contents

- [Method](#method), [main results](#main-results) and [qualitative example](#qualitative-example)
- [Project structure](#project-structure) and [installation](#installation)
- [Training](#training), [inference](#inference) and [evaluation](#evaluation)
- [Citation](#citation), [acknowledgements](#acknowledgements) and [license](#license)

## Method

![EpiSelect builds a memory for each candidate, compares candidates and their memories, and assigns rewards to intermediate decisions.](assets/time-select-v2.png)

Overview of the proposed framework. (a) Episodic Memory Construction sequentially processes temporal video blocks and progressively accumulates query-relevant evidence into structured episodic memories. (b) Evidence Synthesis jointly reasons over the candidate segments and their fine-grained episodic memories to perform cross-candidate comparison and final selection. (c) Step-wise Policy Optimization provides dense supervision by combining confidence-aware scoring, step-wise credit assignment, and step-wise group-relative normalization.

## Main results

The paper reports rank-one recall (R1) at two temporal intersection-over-union (IoU) thresholds and mean IoU (mIoU). All three metrics are percentages.

| Benchmark | Split | R1@0.3 | R1@0.5 | mIoU |
| --- | --- | ---: | ---: | ---: |
| TACoS | Test | 68.81 | 57.59 | 52.76 |
| Ego4D-NLQ v1 | Validation | 23.13 | 16.39 | 16.21 |
| Ego4D-NLQ v2 | Validation | 28.58 | 19.84 | 19.97 |

## Qualitative example

![TACoS example showing video frames, memories for two candidate segments, and the evidence used for selection.](assets/visualization-cropped.png)

Qualitative comparison between EpiSelect and UniTime on TACoS. EpiSelect preserves fine-grained temporal evidence through episodic memory, enabling it to distinguish the target moment from semantically similar hard-negative candidates.

## Project structure

| Path | Contents |
| --- | --- |
| [data/](data/) | Filtered training annotations and evaluation candidate sets |
| [dataset/](dataset/) | Dataset registration, video preprocessing and prompts |
| [model/plugin/](model/plugin/) | Multi-turn scheduler and inference client |
| [model/template/](model/template/) | Qwen3-VL video template |
| [model/reward/](model/reward/) and [model/trainer/](model/trainer/) | Reward functions and step-wise GRPO trainer |
| [scripts/](scripts/) and [eval/](eval/) | Training, serving, inference and evaluation entry points |

## Installation

Use Linux with NVIDIA GPUs, Python 3.11, CUDA 12.8 and FFmpeg. Clone the repository and activate the environment in each terminal. Run the scripts from the repository root.

```bash
git clone https://github.com/Yisen-Feng/EpiSelect.git
cd EpiSelect
conda create -n episelect python=3.11 -y
conda activate episelect
python -m pip install -r requirements-reference.txt
```

The [reference dependency list](requirements-reference.txt) targets PyTorch 2.8.0, vLLM 0.11.0 and the Swift 3.x APIs used by the template and trainer. Install CUDA-compatible builds of PyTorch and FlashAttention for your system. Training also requires DeepSpeed. The training environment used ms-swift 3.10.0.dev0, FlashAttention 2.8.3 and a [patched](https://github.com/deepspeedai/DeepSpeed/commit/ee492c30a716474578d6d42115f2698ab131ab79) DeepSpeed 0.15.4 build. [Swift source revision](https://github.com/modelscope/ms-swift/tree/0ab69b75d8a95289721fa6b65148232069dce570)

## Usage

In each terminal, set the benchmark and the directory containing its videos. For Ego4D-NLQ, use the clips named by the annotations.

```bash
export BENCHMARK=tacos
export TACoS_VIDEO_DIR=/path/to/tacos/videos

# For Ego4D-NLQ, use these two lines instead:
# export BENCHMARK=nlq-v1  # or nlq-v2
# export NLQ_VIDEO_DIR=/path/to/ego4d/nlq/clips
```

### Training

Training starts from `Qwen/Qwen3-VL-8B-Instruct`. To use a local copy, set `MODEL_PATH` in both training terminals. By default GPUs 0–3 train the model and GPU 4 serves rollouts.

```bash
# Terminal 1
bash scripts/rollout.sh

# Terminal 2, once the rollout service is ready
bash scripts/train.sh
```

The scripts train for one epoch and save every 200 steps under `result/train/$BENCHMARK/checkpoints/`. The paper uses step 800 for TACoS, 1199 for NLQ v1 and 1600 for NLQ v2.

### Inference and evaluation

Download the selected checkpoint once from [iLearn-Lab/EpiSelect](https://huggingface.co/iLearn-Lab/EpiSelect). The command and server use the same local directory.

```bash
hf download iLearn-Lab/EpiSelect --include "$BENCHMARK/*" --local-dir ../EpiSelect-models
```

```bash
# Terminal 1 (GPU 0)
bash scripts/serve.sh

# Terminal 2, once the model server is ready
bash scripts/infer.sh
bash scripts/evaluate.sh
```

Predictions and `score.json` are written under `result/inference/$BENCHMARK/<split-name>/`. In `score.json`, `fail_num=0` scores the original top-ranked proposals and `fail_num=1` scores EpiSelect with the confidence threshold of 5. Both use the complete annotation set.

To evaluate your own checkpoint, set `MODEL_PATH` to its directory in the serving terminal and choose a fresh `RUN_DIR` in both inference terminals. Reuse that output directory to resume predictions for the same model and inputs.

## Citation

```bibtex
@misc{feng2026episelectepisodicmemorybasedselection,
  title={EpiSelect: Episodic Memory-Based Selection for Long Video Moment Localization},
  author={Yisen Feng and Haoyu Zhang and Meng Liu and Qiaohui Chu and Weili Guan and Liqiang Nie},
  year={2026},
  eprint={2612.07317},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.07317},
}
```

## Acknowledgements

We thank the [Qwen](https://github.com/QwenLM/Qwen3-VL), [ms-swift](https://github.com/modelscope/ms-swift) and [vLLM](https://github.com/vllm-project/vllm) teams for the model and training and inference tools, the [OSGNet](https://github.com/iLearn-Lab/CVPR25-OSGNet) authors for the candidate generator, and the [TACoS](https://www.coli.uni-saarland.de/projects/smile/contents/tacos.html) and [Ego4D](https://github.com/facebookresearch/Ego4d) teams for the benchmarks.

## License

The EpiSelect code is released under the [MIT License](LICENSE).
