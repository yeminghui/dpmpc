# DPMPC: Diffusion Policy Model Predictive Control


Official implementation of [DPMPC: Learning Diffusion Priors for Model Predictive Control](https://arxiv.org/abs/2611.37845)
by Minghui Ye and Ahmed H. Elsheikh.

## Overview

<p align="center">
  <img src="assets/Method.png" alt="DPMPC method overview" width="100%">
</p>

Model predictive control (MPC) methods such as TD-MPC2 and BMPC use a policy prior to propose candidate
trajectories and to learn the value function. When the prior differs from the planner that actually acts,
this *actor divergence* biases value estimates. A Gaussian prior cannot fully represent a non-Gaussian
planner action distribution, limiting how closely the prior can match the planner. DPMPC replaces the
Gaussian prior with an expressive **diffusion prior** trained to match the planner's action distribution:

- **Generalized lazy reanalyze** keeps a small FIFO buffer of recent MPC plans for each replay state
  (`num_experts`). It estimates the planner's distribution from these plans without re-running MPC at every
  policy update.
- **Advantage-weighted score matching** fits the diffusion prior to this estimate and puts more weight on
  high-value actions (`weight_beta`).


## Installation

Dependencies can be installed with conda:

```
conda env create -f environment.yaml
conda activate dpmpc
```

`environment.yaml` installs the dependencies for DMControl. Other domains (MyoSuite, HumanoidBench,
Meta-World, ManiSkill2) can be installed by following the comments in that file.

## Training

Run from the `dpmpc/` directory:

```
cd dpmpc
python train.py task=dog-run steps=2000000 seed=1
```

Key configuration options:

| Option | Default | Meaning |
|---|---:|---|
| `num_experts` | `2` | Planner-distribution slots retained per transition |
| `reanalyze_interval` | `10` | Updates between reanalysis passes |
| `weight_beta` | `0.5` | Advantage-weighting temperature |
| `diffusion_n_timesteps` | `20` | Diffusion denoising steps |

See [dpmpc/config.yaml](dpmpc/config.yaml) for the complete configuration.


## Evaluation

```
cd dpmpc
python evaluate.py task=dog-run checkpoint=/path/to/final.pt save_video=true
```


## Citation
If you find this work useful, please consider citing our paper.
```
@article{ye2026dpmpc,
  title={DPMPC: Learning Diffusion Priors for Model Predictive Control},
  author={Ye, Minghui and Elsheikh, Ahmed H.},
  journal={arXiv preprint arXiv:2611.37845},
  year={2026}
}
```

## Acknowledgements

This code is built on [BMPC](https://github.com/wertyuilife2/bmpc) and [TD-MPC2](https://github.com/nicklashansen/tdmpc2).
