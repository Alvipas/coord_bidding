# §5 Solution Method

Three components: (1) scenario tree lower bound, (2) reoptimization heuristic, (3) information relaxation upper bound.

---

## 5.1 Scenario Tree Lower Bound (Algorithm 1)

### Theoretical Basis (Proposition 3)

If R_t(x_t, ξ_t) is concave in ξ_t for all t, the optimal value of (10) with scenario tree ξ̃ as stochastic process is a **lower bound** on the true optimal value.

The key: replacing ξ by a scenario tree ξ̃ constructed via conditional means (eq. 19):

$$\tilde{\xi}_t = \mathbb{E}[\xi_t | \tilde{\mathcal{F}}_t] \tag{19}$$

yields ξ̃_t values that are conditional means of ξ_t. By Jensen's inequality and concavity of R_t:

$$\mathbb{E}\left[\sum_t R_t(x_t, \xi_t)\right] \geq \mathbb{E}\left[\sum_t R_t(x_t, \tilde{\xi}_t)\right]$$

so the tree objective lower-bounds the original.

### Tree Representation

The scenario tree is a filtration F̃ = (F̃_1, …, F̃_T). At stage t, the tree has L_t nodes with L_0 ≤ L_1 ≤ … ≤ L_T terminal nodes. Node sets: N_t = {1, …, L_t}. Child set of node k at stage t: S_{tk} ⊆ N_{t+1}, with N_{t+1} = ∪_{k∈N_t} S_{tk}.

Node probabilities q_{tk} satisfy: q_{0,1} = 1 and q_{t+1,l} = q_{t,k} · (1/|S_{tk}|) for l ∈ S_{tk}.

### Algorithm 1 (Scenario Tree Generation)

**Input:** initial node ξ̃_0, target terminal nodes L_T, sample size N
**Output:** scenario tree (nodes, edges, probabilities)

```
1:  Set ξ̃_{0,1} ← {ξ_0}, Ξ̃_{0,1} ← {ξ_0}, q_{0,1} = 1
2:  for t = 1 to T do
3:      for every k ∈ N_{t-1} do
4:          Set D_k ← ∞, S_{t-1,k} ← ∅
5:          for j = 1 to L_t do
6:              i ← argmax_{k'} {D_{k'}: k' ∈ N_{t-1}}
7:              Sample (ξ̃^n_{tk}, ξ̃^n_{t-1,k})_{n=1}^N from ξ̃_{t-1,k}
8:              {ξ̃_{tk}} ← arg min Σ_n min_{k∈S_{t-1,i}} ||ξ̃^n_t − ξ̃_{tk}||²  [k-means]
9:              Ξ̃_{tk} ← {ξ̃^n_t | k = argmin_{m∈S_{t-1,i}} ||ξ̃^n_t − ξ̃_{tm}||²}
10:             q_{tk} ← q_{t-1,i} · (1/N) Σ_n 1_{Ξ̃_{tk}}(ξ̃^n_t)
11:             D_i ← Σ_n min_{m∈S_{t-1,i}} ||ξ̃^n_{t-1} − ξ̃_{t-1,m}||²
12:         end for
13:     end for
14: end

```

**Martingale correction (Remark 1):** Successors of every node are shifted by a constant so that (19) holds, preserving E[ξ̃_t | ξ̃_{t-1} = ξ̃_{t-1,j}] = ξ̃_{t-1,j}.

**Node count schedule (eq. 37):**

$$L_t = \lfloor t L_T / T \rfloor, \quad t = 1, \ldots, T-1 \tag{37}$$

so nodes grow approximately linearly. Paper uses L_T = 10,000; demos use L_T ≤ 300.

### Wasserstein Distance (Definition 1, eq. 22)

$$W_2(\xi, \tilde{\xi}) = \left(\inf_\pi \int_{\mathbb{R}^d \times \mathbb{R}^d} \|\xi - \tilde{\xi}\|_2^2 \, \pi(d\xi, d\tilde{\xi})\right)^{1/2} \tag{22}$$

where the infimum is over all couplings π with marginals Q and Q̃ respectively. Algorithm 1 minimizes the nested Wasserstein distance between the original process ξ and the tree ξ̃.

---

## 5.2 Reoptimization Heuristic (RH)

An **implementable policy** obtained by solving the scenario tree SP once for the first-stage solution, then proceeding greedily.

### First-stage solution (eq. 26)

$$\tilde{x}_1 \in \arg\max_{x_1 \in \mathcal{X}_1(x_0)} \left\{\mathbb{E}\left[R_1(x_1, \tilde{\xi}_1) + \max_{x_{t}, t>1} \mathbb{E}\left[\sum_{t=2}^{T} R_t(x_t, \tilde{\xi}_t) : x_t \triangleleft \mathcal{F}_t\right]\right]\right\} \tag{26}$$

### Subsequent stages (eq. 27)

For t = 2, …, T, generate N sample paths ξ̃^n, fix x̃^n_1 = x̃_1, and solve the deterministic receding-horizon problem:

$$(\tilde{x}^n_t, \tilde{x}^n_{t+1}, \ldots, \tilde{x}^n_T) \in \arg\max_{x_s \in \mathcal{X}_s(\tilde{x}^n_{s-1})} \left\{R_t(x_t, \tilde{\xi}^n_t) + \sum_{s=t+1}^{T} R_s(x_s, \mathbb{E}[\tilde{\xi}^n_s])\right\} \tag{27}$$

The lower bound estimate is the sample average of total immediate rewards:

$$N^{-1} \sum_{n=1}^{N} \sum_{t=1}^{T} R^n_t(\tilde{x}^n_t, \tilde{\xi}^n_t)$$

### Sequential Bidding (eq. 28–29)

A sequential strategy ignores intraday opportunities in DA bids. First stage (eq. 28):

$$\tilde{x}_1 \in \arg\max_{x_1 \in \mathcal{X}_1(x_0)} \{\mathbb{E}[R_1(x_1, \tilde{\xi}_1)]\} \tag{28}$$

Subsequent stages (eq. 29): greedy myopic decisions maximizing only current reward:

$$\tilde{x}^n_t = \arg\max_{x_t \in \mathcal{X}_t(\tilde{x}^n_{t-1})} \{R_t(x_t, \tilde{\xi}^n_t)\} \tag{29}$$

---

## 5.3 Information Relaxation Upper Bound (Proposition 4)

### IR Relaxation (eq. 30)

The relaxed problem with penalty functions w_t : ∏R^{n_s} × Ω → ℝ (eq. 30):

$$\tilde{V}_1(x_0, \xi_0) := \mathbb{E}\left[\sum_{t=1}^{T} \max_{x_t \in \mathcal{X}_t(x^{t-1})} R_t(x_t, \xi_t) - (w_t(x^t, \omega) - \mathbb{E}[w_t(x^t, \omega) | \mathcal{F}_t])\right] \tag{30}$$

This is an upper bound: $\tilde{V}_1(x_0, \xi_0) \geq V_1(x_0, \xi_0)$ (Brown et al. 2010).

### Bilinear Penalty Functions (eq. 32)

Restrict to penalties of the form (eq. 32):

$$w_t(x_t, \xi_{t+1}) = \langle x_t, A_t \xi_{t+1} \rangle \tag{32}$$

for matrices A_t of fitting dimension. The minimax problem (eq. 33):

$$\min_{A_t \in \mathbb{R}^{n_t \times d_t}} \mathbb{E}\left[\sum_{t=1}^{T} \max_{x_t \in \mathcal{X}_t(x^{t-1})} R_t(x_t, \xi_t) - (\langle x_t, A_t \xi_{t+1} \rangle - \mathbb{E}[\langle x_t, A_t \xi_{t+1} \rangle | \mathcal{F}_t])\right] \tag{33}$$

### Equivalence to Constrained Maximization (Proposition 4, eq. 34)

If ξ_t is finitely supported, (33) is equivalent to (eq. 34):

$$\max_{x_t} \mathbb{E}\left[\sum_{t=1}^{T} R_t(x_t, \xi_t)\right]$$
$$\text{s.t.} \quad x_t \in \mathcal{X}_t(x^{t-1}), \quad x_t \triangleleft \mathcal{F}_T$$
$$\mathbb{E}[x_{ti}(\xi_{t+1,j} - \mathbb{E}[\xi_{t+1,j} | \mathcal{F}_t])] = 0, \quad \forall t \in [T], i \in [n_t], j \in [d_t] \tag{34}$$

The Lagrangian minimax (eq. 35–36):

$$\max_{x_t} \min_{A_t} \mathbb{E}\left[\sum_t R_t(x_t, \xi_t) + \sum_{i,j} a_{t,ij} \mathbb{E}\left[x_{ti}(\xi_{t+1,j} - \mathbb{E}[\xi_{t+1,j} | \mathcal{F}_t])\right]\right] \tag{35}$$

By LP minimax theorem (eq. 36):

$$\max_{x_t} \min_{A_t} \mathbb{E}\left[\sum_t R_t(x_t, \xi_t) + \sum_{i,j} a_{t,ij} \mathbb{E}\left[x_{ti}(\xi_{t+1,j} - \mathbb{E}[\xi_{t+1,j} | \mathcal{F}_t])\right]\right] \tag{36}$$

This is solved via sample average approximation. The sample approximation of the equality constraint (34) becomes:

$$\sum_{n \in [N]} x^n_{ti} \tilde{\varepsilon}^n_{t+1,j} = 0$$

---

## Notation Summary

| Symbol | Meaning |
|---|---|
| L_t | Number of nodes at stage t in scenario tree |
| L_T | Number of terminal nodes (paper: 10,000; demo: ≤ 300) |
| N | Sample size for tree construction and simulation |
| q_{tk} | Probability of node k at stage t |
| S_{tk} | Set of child nodes of k at stage t |
| W_2 | Wasserstein-2 distance |
| ξ̃_t | Scenario tree conditional mean process (eq. 19) |
| x̃_1 | First-stage solution from scenario tree SP |
| w_t | Penalty function in IR relaxation |
| A_t | Bilinear penalty coefficient matrix at stage t |
| V_1 | True optimal value |
| Ṽ_1 | IR upper bound |
| RH | Reoptimization heuristic (lower bound policy) |
| SP | Scenario program lower bound |
| IR | Information relaxation upper bound |
| PI | Perfect information upper bound (clairvoyant) |
