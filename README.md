# Lotka–Volterra Amortized Inference Simulation

**Summary-Network Size vs. Hand-Crafted Statistics**

> A formatted PDF version of this document is available at [`docs/simulation_description.pdf`](docs/simulation_description.pdf).

This document describes my simulation. We agreed it would be interesting to investigate how the summary network size influences the quality of amortized methods. I searched online for an adequate setting. I found the following tutorial by Hans Olischläger: [BayesFlow Lotka–Volterra point estimation tutorial](https://github.com/bayesflow-org/bayesflow/blob/main/examples/Lotka_Volterra_Point_Estimation.ipynb). This uses the Lotka–Volterra (LV) model (as far as I have read in papers, this is a standard setting to test simulation based inference methods) and BayesFlow. It basically does the following: First it shows how to do point estimation using hand-crafted expert statistics, then it shows how the full posterior can be approximated and lastly it uses learned summary statistics instead of expert statistics. This general idea is already quite close to what I had in mind, but it is meant as a tutorial rather than an investigation of performance, so it does not systematically compare expert vs learned summary statistics and it does not vary the size of the summary network. For a more detailed comparison of my simulation with the tutorial of Hans Olischläger see [Comparison: Olischläger tutorial vs. my simulation](#comparison-tutorial-of-olischläger-vs-my-simulation).

My simulation compares how the size of the summary network affects the quality of posterior approximation using a normalizing flow (more specifically a coupling flow) for the minimization of the forward KL-divergence. For the summary network I use a time series transformer, since the data is prey and predator population over time. As of now, I have six different network architectures, which I compare: (1) Four summary-networks of different sizes ($d_s \in \{2,4,8,20\}$), (2) one time I replace the summary network with hand-crafted expert statistics ($d_e = 8$) (3) and one time I replace the summary network with nothing, so I feed in the observations directly. The dimension of the parameter of interest, that is the parameters of the Lotka-Volterra model, is $4$, so the expert summary statistics and one of the summary networks corresponds to the rule of thumb that the summary network size should be roughly twice the number of parameters of interest. One idea to extend this simulation would be to add summary networks that are explicitly catered to learn summary statistics like the ones mentioned in Chapter 4.1 of the main paper. Specifically I could add the mutual information neural estimator (MINE) as well as the one based on the Jenson-Shannon divergence. This would complement my intended theoretical explanation slides on these neural summary statistics nicely.

I now describe the simulation in more detail.

---

## Table of contents

1. [The Lotka–Volterra (LV) model](#the-lotkavolterra-lv-model)
2. [Inference architecture](#inference-architecture)
3. [Experimental design](#experimental-design)
4. [Data flow through network](#data-flow-through-network)
5. [Training hyperparameters](#training-hyperparameters)
6. [Evaluation](#evaluation)
7. [Results](#results)
8. [Comparison: Olischläger tutorial vs. my simulation](#comparison-tutorial-of-olischläger-vs-my-simulation)
9. [Critique and to-dos](#critique-and-to-dos)
10. [References](#references)
11. [Repository setup and usage](#repository-setup-and-usage)

---

## The Lotka–Volterra (LV) model

The LV model describes prey ($u$) and predator ($v$) populations via two differential equations:

$$
\frac{du}{dt} = \alpha u - \beta u v, \qquad
\frac{dv}{dt} = \delta u v - \gamma v.
$$

The parameters of interest are: $\theta = (\alpha, \beta, \gamma, \delta)$, which describe how fast prey and predators reproduce $(\alpha, \gamma)$ and how fast prey gets eaten by predators $(\beta, \delta)$. In reality these parameters are unknown, while in this simulation I draw them. So, in reality I would have to infer these parameters from observed population trajectories over time. In this simulation I also do this inference, but the ground truth parameters are available, so I can asses how well each inference method works.

---

## Inference architecture

The whole simulation architecture has three main ingredients.

1. The **Simulator** generates parameters and corresponding population trajectories $(\theta, x)$.
2. The **Summary network** (if it exists) maps the population trajectories $x$ to a fixed vector $h_\psi(x)$. The summary network is a time series transformer, as the data is population over time.
3. The normalizing **Coupling flow** targets to minimize the forward KL between the true posterior and the approximation $q_\phi(\theta \mid h_\psi(x))$.

The `Summary network` and `Coupling flow` parameters are trained jointly on the simulated data.

### Simulator

For the simulation draws I use `bf.simulators.LotkaVolterra()` (this is also used by Lueckmann et al., SBIBM 2021). Specifically I use the following parameters:

- **Prior:** independent log-normal on each of the four parameters ($d_\theta = 4$).
- **Time horizon:** $T = 20$ with `subsample="original"` yielding $T_{\mathrm{obs}} = 10$ evenly spaced observation times.
- **Observations:** prey and predator counts at each time point $\Rightarrow$ tensor shape $(T_{\mathrm{obs}}, 2) = (10, 2)$ per simulation.
- **Noise:** log-normal observation noise with $\sigma = 0.1$.
- **Initial conditions:** $u_0 = 30$, $v_0 = 1$ (defaults).

### Summary network

For the summary network, I use a time series transformer network with fixed capacity across all summary arms (only $d_s$ changes):

- `embed_dims = (64, 64, 64)`
- `num_heads = (4, 4, 4)`
- `mlp_depths = (2, 2, 2)`, `mlp_widths = (128, 128, 128)`
- `time_embed_dim = 8`

The transformer applies self-attention with Time2Vec time embeddings.

### CouplingFlow

The used normalizing flow is always the same: A coupling flow with `CouplingFlow(depth=6)` with affine coupling layers. Using this depth hopefully gives enough expressiveness without too many additional trainable parameters.

---

## Experimental design

### Six experimental arms

My experiment currently has six experimental arms (i.e. different network architectures). The table below lists all experimental arms used.

| Summary Network | Mode | Output dim $d_{\mathrm{o}}$ | Description |
|-----------------|------|----------------------------|-------------|
| `none` | raw | 20 | Flattened $(T,2)$ series, no summary net |
| `half` | summary | 2 | Learned summary, $d_s = \tfrac{1}{2}\, d_\theta$ |
| `1x` | summary | 4 | Learned summary, $d_s = 1 \times d_\theta$ |
| `2x` | summary | 8 | Learned summary, $d_s = 2 \times d_\theta$ |
| `5x` | summary | 20 | Learned summary, $d_s = 5 \times d_\theta$ |
| `expert` | expert | 8 | Hand-crafted expert statistics, no summary net |

### General configuration used

- **Shared data:** for each random seed, all experimental arms train on the same simulated train/validation/test splits.
- **Fixed simulation budget:** 10,000 train / 500 val / 300 test simulations.
- **Fixed flow architecture:** `CouplingFlow(depth=6)` for all six experimental arms.
- **Fixed summary capacity:** internal transformer dimensions identical; only $d_s$ varies.
- **Multiple seeds:** I run the simulation three times, every time with a different seed (seed $\in \{0, 1, 2\}$).

---

## Data flow through network

Here I describe how the data flows through the network with a special emphasis on the dimension of the tensors.

### Summary-network arms (`half`, `1x`, `2x`, `5x`)

| Stage | Variable | Shape | Notes |
|-------|----------|-------|-------|
| Simulator | `parameters` | $(N, 4)$ | Target $\theta$ |
| Simulator | `observables` | $(N, 10, 2)$ | Prey + predator time series |
| After standardize | `observables` | $(N, 10, 2)$ | Per-feature scaling |
| Summary net input | $x$ | $(N, 10, 2)$ | TimeSeriesTransformer |
| Summary net output | $h_\psi(x)$ | $(N, d_s)$ | $d_s \in \{2,4,8,20\}$ |
| Flow input | $h_\psi(x)$ | $(N, d_s)$ | Flow sees summary only |
| Flow target | $\theta$ | $(N, 4)$ | forward KL minimization |

**Dimension description.** Axis 1 ($N$) is the batch dimension. Axis 2 ($T=10$) indexes time points. Axis 3 ($C=2$) is prey (channel 0) and predator (channel 1) counts.

### Raw observation arm (`none`)

Without the summary network, data flows like this:

| Stage | Shape | Notes |
|-------|-------|-------|
| `observables` | $(N, 10, 2)$ | Used to build flat version |
| `observables_flat` | $(N, 20)$ | Flattening of $(T,C)$ |
| Flow input | $(N, 20)$ | Passed directly; no summary net |
| Flow target | $(N, 4)$ | forward KL minimization |

Here not using a summary network should be quite bad, as it completely removes the temporal structure. The flow must learn temporal structure implicitly from the flattened vector. I expect this to not work well.

### Expert statistics arm (`expert`)

| Stage | Shape | Notes |
|-------|-------|-------|
| `observables` | $(N, 10, 2)$ | Used to compute expert statistics |
| `expert_stats` | $(N, 8)$ | expert statistics |
| Flow input | $(N, 8)$ | No summary net |
| Flow target | $(N, 4)$ | forward KL minimization |

The expert statistics I am using describe the mean and variance for prey/predator counts as well as their auto- and cross-correlations. The specific expert statistics I am using right now are:

| Statistic | Count | Formula / method |
|-----------|-------|------------------|
| Mean | 2 | $\bar{x}_{\mathrm{prey}}$, $\bar{x}_{\mathrm{pred}}$ |
| Log-variance | 2 | $\log(\mathrm{Var}(x) + \varepsilon)$ per species |
| Autocorrelation | 2 | Normalized autocorrelation at lag $\{1\}$ per species |
| Cross-correlation | 2 | Normalized cross correlation at lags $\{0,1\}$ |

---

## Training hyperparameters

I currently do not optimize hyperparameters like the learning rate to ensure comparability across experimental arms and save simulation time.

| Hyperparameter | Value |
|----------------|-------|
| Training simulations | 10,000 |
| Validation simulations | 500 |
| Test simulations | 300 |
| Epochs | 150 |
| Batch size | 128 |
| Learning rate | $10^{-3}$ |
| Optimizer | AdamW |
| CouplingFlow depth | 6 |
| Random seeds for train, val, test | 0, 1, 2 |

---

## Evaluation

### No full posterior available

One drawback of the LV-model is that the true posterior is not available, so I cannot do a direct comparison of the approximate posterior distribution from my network architectures to a ground truth distribution. However, the true parameters are available, so I can calculate different metrics that correspond to how far off the network posterior predictions are from the true parameters.

The simplest metrics I calculate are: Root mean square error (RMSE), Normalized RMSE (NRMSE).

I also calculate calibration metrics where the idea is to draw $M$ samples from my estimated posterior and check whether these samples fall below or above the true value. Specifically, for test case $i$, parameter $j$, and $M$ posterior samples $\theta_{ij}^{(m)}$ I calculate the simulation based calibration (SBC) score:

$$
r_{ij} = \frac{1}{M} \sum_{m=1}^{M}
\mathbf{1}\bigl\{ \theta_{ij}^{(m)} \le \theta_{ij}^{\mathrm{true}} \bigr\}.
$$

Under a well-calibrated posterior, $r_{ij}$ should be uniformly distributed on $[0,1]$ across many simulated test cases (this is basically the probability integral transform logic known from copulas, for instance). The mean rank should be approximately $0.5$.

As a measure of how close the empirical rank distribution is to uniformity, I report the Kolmogorov–Smirnov (KS) distance. Let $\{r_1,\ldots,r_n\}$ denote the SBC ranks for one parameter (pooled over test cases), and let

$$
\hat{F}_n(t) = \frac{1}{n}\sum_{k=1}^{n} \mathbf{1}\{r_k \le t\}, \qquad t \in [0,1],
$$

be the empirical cdf. Under perfect calibration, $\hat{F}_n$ should match the CDF of $\mathrm{Uniform}(0,1)$, which is $F_U(t)=t$. The KS statistic is the maximum absolute deviation between the two:

$$
D_{\mathrm{KS}} = \sup_{t \in [0,1]} \bigl|\hat{F}_n(t) - t\bigr|.
$$

Values close to zero indicate that the rank histogram is close to uniform; larger values indicate miscalibration.

### Metrics

| Metric | Formula / definition | Better |
|--------|----------------------|--------|
| RMSE | $\sqrt{\mathbb{E}[(\mathbb{E}[\theta \mid x] - \theta^{\mathrm{true}})^2]}$ | lower |
| NRMSE | RMSE $/ \mathrm{Std}(\theta^{\mathrm{true}})$ | lower |
| SBC mean rank | Mean rank statistic | closer to 0.5 |
| SBC KS stat | $D_{\mathrm{KS}}$ above | lower |

---

## Results

I ran the simulation 3 times, each time with a different seed (seed $\in \{0,1,2\}$). That means I have a total of 18 runs (6 experimental arms times 3 runs for each arm). All runs used the full simulation budget (10,000 train / 500 val / 300 test), 100 training epochs, and 1,000 posterior samples per test case for evaluation. The NRMSE is computed from the estimated posterior mean compared to the simulator ground-truth parameters, averaged over the four LV-model parameters. Out of the total 18 runs three were unstable in the sense that the NRMSE completely blew up. I am not sure how to interpret this (instability inherent of the method using too small or no summary networks or something I should worry about). In any case, to have a sensible interpretation I report these runs separately and interpret the main results using only the 15 stable runs.

### Unstable runs

Here is a table that documents which runs were unstable, i.e. had a blowup of NRMSE for at least one LV-model parameter. The unstability happened for the smallest networks (`half`, `1x`) and for no network at all.

| Arm | Summary size $d_s$ | Seed | Mean NRMSE |
|-----|-------------------|------|------------|
| `half` | 2 | 1 | 4585 |
| `1x` | 4 | 0 | 2393 |
| `none` | — | 1 | 456 |

### Effect of summary-network size on NRMSE (stable runs only)

The table below shows the mean NRMSE averaged over the four LV-model parameters and averaged over stable seeds.

| Arm | $d_s$ | Stable seeds | Mean NRMSE |
|-----|-------|--------------|------------|
| `half` | 2 | 0, 2 | 0.72 |
| `1x` | 4 | 1, 2 | 0.30 |
| `2x` | 8 | 0, 1, 2 | 0.22 |
| `5x` | 20 | 0, 1, 2 | 0.22 |
| `expert` | 8 | 0, 1, 2 | 0.41 |
| `none` | — | 0, 2 | 0.31 |

For the learned summary arms, quality improves when moving from $d_s = 2$ to $d_s \ge 4$, and is best at $d_s \in \{8, 20\}$. There is no difference between $d_s=8$ and $d_s=20$, so I would interpret this to say the rule of thumb of having twice the parameter dimension is given support by this data.

The expert statistics perform clearly worse than the best learned summary networks. Surprisingly, they also perform worse than having no summary network at all, but this only takes into account stable runs, so the caveat is that no summary network resulted in an unstable run which the expert statistics did not. Also, the expert statistics were chosen relatively ad hoc by me, so a better expert might make the expert statistics arm perform better.

### SBC rank statistics

| Arm | Mean SBC rank | Mean $D_{\mathrm{KS}}$ |
|-----|---------------|------------------------|
| `half` | 0.497 | 0.053 |
| `1x` | 0.503 | 0.067 |
| `2x` | 0.503 | 0.064 |
| `5x` | 0.503 | 0.058 |
| `expert` | 0.503 | 0.047 |
| `none` | 0.500 | 0.054 |

Compared to the NRMSE results, here there are almost no discernible differences between the experimental arms. Even the unstable runs produce reasonable SBC rank statistics, so I did not exclude any run from this table. My interpretation of this is that the unstable runs likely produce extremely heavy-tailed and skewed posteriors. In that case, the NRMSE will be very high, as the heavy-tails make the average predicted parameter explode. However, the SBC rank can still be fairly close to 0.5, if the median is stable.

---

## Comparison tutorial of Olischläger vs my simulation

Let me quickly give some details of how my simulation deviates from the tutorial by Hans Olischläger: [BayesFlow Lotka–Volterra point estimation tutorial](https://github.com/bayesflow-org/bayesflow/blob/main/examples/Lotka_Volterra_Point_Estimation.ipynb).

**Different aims.** The main difference is due to a difference in aims. The tutorial aims to quickly show how a whole amortized inference workflow can look like for the example of the LV-model. My aim is to specifically assess posterior quality as a function of the summary network size. Therefore, the tutorial never varies the summary network size.

**Different summary networks.** The tutorial uses a `TimeSeriesNetwork` (recurrent/convolutional) as a summary network. I use the `TimeSeriesTransformer` which has more parameters especially due to the self-attention heads. But these self-attention heads are well suited to extract global trends from the time series, so I thought it is a good choice as long as training time does not explode.

**Different inference networks.** The tutorial uses `FlowMatching` as the inference network for the full posterior. I use a `CouplingFlow`. I opted for this choice, as it is also covered in the main paper as a popular approach for forward KL-divergence minimization and I therefore plan to cover the architecture of coupling flows in my presentation anyways. Since presentation time is limited, I want to stick to the already explained coupling flow, rather than use flow matching, which I would need to understand and explain additionally. Also, the inference network is not the main interest in my experiment, so I think something reliable and standard suffices, I do not need to experiment here additionally.

**Different expert statistics.** The tutorial's expert statistics are $10$-dimensional and include a dominant-period feature estimated from a periodogram plus autocorrelations at lags $\{2,5\}$. My expert statistic is $8$-dimensional, omits the period term, and uses autocorrelation at lag $\{1\}$ with cross-correlation at lags $\{0,1\}$ (see expert statistics table above). The choice of $8$ expert statistics is not random, it is meant to match the rule of thumb to have double as many statistics as the dimensionality of the parameter of interest ($4$ for LV-model).

**Different evaluation metrics.** The tutorial uses mostly visual metrics, as it just wants to show how the methods work. I aim for a more quantitative analysis and therefore use more quantitative measures (see [Evaluation](#evaluation)) and report numerical results in [Results](#results).

---

## Critique and to-dos

I have two big points of critique that I would like to talk about in the meeting.

**(1)** This critique is baked into the simulation setting: The LV-model does not admit a specific Bayesian posterior, so the methods have to be evaluated with respect to the distance between parameters estimated from the approximated posterior compared to the true sampled parameters. More ideal would be to visually assess the approximated posterior and the true posterior side by side and calculate some measure of fit (e.g. Jenson-Shannon-divergence or MMD-discrepancy). I chose the LV-setting on the one hand, because I thought it is an interesting, intuitive application as well as an often used benchmark in simulation based inference. On the other hand, the online tutorial provided a useful starting point. If I really want the above described comparison to the true posterior distribution, I could re-do the analysis in a setting where I can calculate the true posterior analytically.

**(2)** The second critique pertains the results: Firstly, I am unsure whether I should interpret the unstable runs as evidence that the methods are brittle in reality (I would expect too small networks as well as no summary network to be brittle, which is exactly what I see); or whether I should be suspicious of my results as a blowup indicates that "something went wrong". Secondly, the SBC analysis currently is not really enlightening, as all experimental arms, even for blown up runs, look similarly good. This is something I should definitely investigate further to understand what is happening.

There are some things I definitely think I should still do and some things I could do if you think it is sensible and time permits.

**Definite to-dos**

- If I want to interpret the blowups as inherent drawbacks of using too small/no summary networks, I should base this on more runs, so I think it would be a good idea to run the whole analysis on, let us say 7 more seeds, to get a total of 10 runs for each experimental arm. Then if I see no blowup for the well-sized networks, I can be much more sure that blowups happen only for small/no summary networks.
- The main argument for amortized inference is that the training time spent is saved by the inference time that is so much shortened. I could check how the methods perform timewise in training and inference (I already started this a little bit). The hypothesis would be that larger summary networks take more training time, so medium sized ones are preferred if they have similar performance (as they do in my setting).
- So far, I was able to implement the time series transformer in code, but my theoretical understanding of how it works is not good right now. I need to be able to give a good overview of how it works in my talk if I use this simulation.
- Add more evaluation metrics to better understand the results.
- Add visualisations to better understand the results. For instance, add true population dynamic plots versus estimated ones.
- Try more epochs, since validation error is still decreasing even at epoch=100.

**Potential to-dos**

- Add two more experimental arms using the MINE estimator based on the KL-divergence as well as based on the Jenson-Shannon-divergence (see Chapter 4.1 of main paper). This would nicely complement my theoretical discussion of the MINE estimator in the presentation.
- Optimize hyperparameters like the batch size or the learning rate.

---

## References

1. Radev, S. T., et al. *BayesFlow: Learning complex stochastic models with invertible neural networks*. arXiv:2003.06281, 2020.
2. Lueckmann, K., et al. *Benchmarking simulation-based inference*. AISTATS, 2021 (SBIBM Task T.10: Lotka–Volterra).
3. Radev, S. T., et al. *Amortized Bayesian Workflow*. arXiv:2409.04332, 2024.
4. Talts, S., et al. *Validating Bayesian inference algorithms with simulation-based calibration*. arXiv:1804.06788, 2018.
5. Olischläger, H. *Rapid Iteration with Point Estimation – Lotka–Volterra Dynamics*. [BayesFlow example notebook](https://github.com/bayesflow-org/bayesflow/blob/main/examples/Lotka_Volterra_Point_Estimation.ipynb).

---

## Repository setup and usage

Requires **Python 3.11+** (BayesFlow 2.0.12).

```bash
cd Simulation
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export KERAS_BACKEND=tensorflow
export MPLCONFIGDIR="$(pwd)/.matplotlib"
```

Quick sanity check:

```bash
python expert_stats.py
python train.py --pilot --arms expert 2x none --seeds 0
python evaluate.py --arms expert 2x none --seeds 0 --n-samples 200
python plots.py
```

Full thesis sweep:

```bash
python train.py
python evaluate.py
python plots.py
```

LaTeX source for the PDF: [`docs/simulation_description.tex`](docs/simulation_description.tex) (compile with `pdflatex` in `docs/`).
