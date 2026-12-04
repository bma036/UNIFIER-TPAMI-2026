# UNIFIER

**Multimodal Continual Learning with MLLMs from Multi-scenario Perspectives**

Kai Jiang*, Siqi Huang*, Xiangyu Chen, Jiawei Shao, Hongyuan Zhang, Ping Luo, and Xuelong Li  
<sub>*Equal contribution.</sub>

[![MSVQA dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-MSVQA-FFD21E?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/datasets/Kaij00/MSVQA)
[![Browse dataset files](https://img.shields.io/badge/Data-Images%20%26%20annotations-246B68?style=for-the-badge)](https://huggingface.co/datasets/Kaij00/MSVQA/tree/main/data)
[![Read the arXiv preprint](https://img.shields.io/badge/arXiv%20preprint-2511.18507-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.18507)

Can a model still locate small aircraft in satellite imagery after it learns to recognize objects underwater? **MSVQA** tests how visual skills survive changes in camera viewpoint, object scale, and scene conditions. **UNIFIER** learns from each new scenario while retaining earlier visual skills without storing past images or questions.

## MSVQA dataset

MSVQA pairs **21,878 images** with **39,160 question–answer pairs** across four acquisition scenarios. The same image can support a question about the scene and a request to locate individual objects. This makes it possible to measure whether a model that gives the right verbal answer can also point to the visual evidence.

![MSVQA examples from satellite, underwater, drone, and egocentric indoor imagery](https://arxiv.org/html/2511.18507v3/MSVQA_8.png)

- **High altitude · FAIR1M.** Identify aircraft models in satellite imagery and return the boxes for a requested model.
- **Underwater · RUOD.** Count fish or locate marine animals and divers despite color casts and reduced visibility.
- **Low altitude · VisDrone.** Recognize and localize people and vehicles in crowded aerial views. This is the densest scenario, averaging 52.62 objects per image.
- **Indoor · EPIC-KITCHENS.** Identify the camera wearer's activity or ground a named object in a first-person kitchen scene.

### Using the release

Open the **Images & annotations** badge above for `image.zip`, the training and evaluation JSON files, and `split_data.py`. Extract the archive and use the `image` path in each record to pair a frame with its `conversations` entry. The release provides two coordinate formats for the same boxes. The Qwen2.5-VL annotations are in `train_annfiles.json` and `val_annfiles.json`. The corresponding `_ori.json` files retain the original coordinates.

The paper evaluates **5-, 10-, and 20-step streams**. All questions about one image stay in the same step. The VQA score covers counting, category recognition, yes/no questions, and activity recognition. Grounding uses one-to-one box matching at **IoU 0.5** and reports **F1**, so both missed targets and extra predictions affect the score.

## How UNIFIER works

**Vision Representation Expansion (VRE).** Each vision block gains a compact residual branch for a new acquisition scenario. When a scenario returns, training updates its existing branch and freezes the others. A shared projector combines all learned branches in one forward pass, so inference requires no scenario label or learned router.

**Vision Consistency Constraint (VCC).** On current images, UNIFIER aligns pooled branch responses with a shared scenario prototype and constrains the fused representation to stay close to the previous projector's response. This lets a branch learn new visual details while limiting drift in the features passed to the language model.

<p align="center"><img src="https://arxiv.org/html/2511.18507v3/overall_8.png" alt="UNIFIER vision encoder block, scenario-specific residual branches, shared projector, and consistency constraint" width="510"></p>

## Experimental results

**Retention over ten updates.** The preprint plots below follow VQA and grounding F1 as the model moves between scenarios. Each panel evaluates one scenario across the same ten updates.

<a href="https://arxiv.org/html/2511.18507v3/High_10steps.svg"><img src="https://arxiv.org/html/2511.18507v3/High_10steps.svg" width="48%" alt="High altitude: VQA and grounding F1 over ten steps"></a>
<a href="https://arxiv.org/html/2511.18507v3/underwater_10steps.svg"><img src="https://arxiv.org/html/2511.18507v3/underwater_10steps.svg" width="48%" alt="Underwater: VQA and grounding F1 over ten steps"></a>
<a href="https://arxiv.org/html/2511.18507v3/Low_10steps.svg"><img src="https://arxiv.org/html/2511.18507v3/Low_10steps.svg" width="48%" alt="Low altitude: VQA and grounding F1 over ten steps"></a>
<a href="https://arxiv.org/html/2511.18507v3/indoor_10steps.svg"><img src="https://arxiv.org/html/2511.18507v3/indoor_10steps.svg" width="48%" alt="Indoor: VQA and grounding F1 over ten steps"></a>

In the manuscript's expanded **20-step** comparison, UNIFIER improves final-step VQA by **1.92–5.55 points** and final-step grounding F1 by **3.40–5.50 points** over the runner-up continual-learning baseline for each scenario and metric.

**What changes after learning a new scenario?** Each group below follows the same grounding prompt across an update. Compare the first two rows for UNIFIER and the last two for sequential fine-tuning. The boxes show where predictions move, and the heatmaps show how visual responses change.

![Grounding predictions and heatmaps before and after a scenario update for turtles, underwater creatures, aircraft, and fish](https://arxiv.org/html/2511.18507v3/visualization_1.png)

## Citation

```bibtex
@misc{jiang2026unifier,
  title         = {Multimodal Continual Learning with MLLMs from Multi-scenario Perspectives},
  author        = {Kai Jiang and Siqi Huang and Xiangyu Chen and Jiawei Shao and Hongyuan Zhang and Ping Luo and Xuelong Li},
  year          = {2026},
  eprint        = {2511.18507},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2511.18507}
}
```

## Code release

Codex adapted the core UNIFIER algorithm from the original research code for this initial release. This version includes Vision Representation Expansion (VRE) and Vision Consistency Constraint (VCC). We have not yet tested the full training pipeline and will continue to update this repository.

### Roadmap

- [x] Release the core UNIFIER algorithm. (2026-12-04)
- [ ] Add data preprocessing.
- [ ] Add API-based model evaluation and local rule-based scoring.
- [ ] Add FlashAttention support.
- [ ] Add support for Qwen3-VL.
- [ ] Support switching between single-scenario and multi-scenario initial stages.
- [ ] Test multiple hyperparameter settings and validate them experimentally.
- [ ] Document how to configure and run UNIFIER.
