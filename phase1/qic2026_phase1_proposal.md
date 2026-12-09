# QIC-2026 Phase I — Clinical Gene Panel Design

## Team Introduction

**Team:** [Team name] — [institution / affiliation]
**Members:** [Name] (team lead, quantum optimisation), [Name] (machine learning), [Name] (genomics / bioinformatics), [Name] (software engineering).

We are a cross-disciplinary team spanning quantum optimisation, machine learning, and clinical genomics. We have already built a working prototype for this track: an exact reconstruction of the official objective, a verified QUBO formulation, an exact classical ground truth, a chromosome-decomposed QAOA demonstrator, and a learned probe-ranking layer. That prototype is the feasibility evidence behind this proposal. [Add 1–2 concrete credentials per member: publications, prior hackathons, clinical data experience.]

## Proposed Quantum + AI Solution

### 1. The problem

Sidra Medicine needs a sequencing panel of at most budget `B = 100` that covers clinically important genomic targets while controlling off-target risk, GC content, and melting temperature. The track provides 80 targets, 260 candidate probes, a binary coverage matrix `cover.csv`, and the official objective

```
Q(x) = P_B · max(0, Σ_p c_p x_p − B)²
     + ρ Σ_p (off_p / σ_off) x_p
     + γ Σ_p ((GC_p − μ_GC) / σ_GC)² x_p
     + τ Σ_p ((Tm_p − μ_Tm) / σ_Tm)² x_p
     − α Σ_t w_t · min(1, Cov_t)
     + ξ Σ_t (Cov_t − 1)²,
```

with `Cov_t = Σ_p a_{p,t} x_p`, `P_B = 1000`, `ξ = 100`, `ρ = γ = τ = 10`, `α = 1`, `B = 100`, and sample standard deviations over all candidate probes. Lower `Q` is better.

### 2. Scientific insight: separate what is provable from what needs search

The provided `cover.csv` gives every target exactly one covering probe. This is a special case, not an assumption: it means `Cov_t ∈ {0,1}`, so for every feasible panel the coverage terms become linear and the objective collapses to a **0/1 knapsack** plus a one-sided budget penalty. We exploit that structure in three ways:

1. **Exact ground truth.** Dynamic programming over the 65 covering probes proves the global optimum; branch-and-bound independently reproduces it. On the official instance the optimum is `Q = 2861.9212` at cost 100, 48 probes, 63/80 targets, 80.804% weighted coverage.
2. **Benchmark reproduction.** The same objective reproduces the published random-panel benchmark: `Q = 7529.5887` versus the published `7529.6` (absolute error 0.0113). The objective is validated before any optimisation claim is made.
3. **Structural reduction.** Cover edges are same-chromosome and 195 of 260 probes cover nothing. These facts give a polynomial exact solver for this instance and a clean baseline against which every quantum or AI component is measured.

Because we know the correct answer on the provided instance, we can verify that a quantum or AI pipeline is not merely producing a plausible panel.

### 3. General multi-coverer formulation

Real panels are not one-coverer: a target is usually covered by several probes, so `Cov_t` is an integer and the reward `min(1, Cov_t)` and shaping `(Cov_t − 1)²` are genuinely non-linear. We therefore formulate the general problem, not just the provided special case.

For each target `t` with `k_t` covering probes, introduce one-hot variables `z_{t,c}` meaning “target `t` is covered exactly `c` times”, `c = 0..k_t`. Then

```
Σ_c z_{t,c} = 1,                         Σ_c c · z_{t,c} = Σ_{p covers t} x_p,
min(1, Cov_t) = Σ_{c ≥ 1} z_{t,c},       (Cov_t − 1)² = Σ_c (c − 1)² z_{t,c}.
```

The two equalities are enforced with a quadratic penalty `P`; the budget penalty is encoded exactly with power-of-two slack bits. With `P` above a conservative bound on the remaining objective range, for every probe selection `x`

```
min_{z, slack} E(x, z, slack) = Q(x).
```

This is an **exact reformulation**, not a relaxation. We verify it by brute force on small multi-coverer instances: all subsets of probes, all one-hot assignments, and all slack assignments agree with the official evaluator.

### 4. The AI layer: learned instance reduction, not a black box

The AI component answers a concrete question: *which probes deserve to enter the quantum QUBO when the candidate set is large?* We train a gradient-boosted ranker on exact-labelled small panels. Probe features are cost, probe quality, off-target/GC/Tm deviations, degree, covered clinical weight, and target scarcity `1/k_t`. The label is a Boltzmann-weighted optimal-panel membership frequency from exact enumeration, which is smoother than a single binary optimal panel. The model is trained on small instances and evaluated on **held-out instances**, not held-out rows.

Two safeguards keep the reduction honest:

* **Exact kernel.** Probes that cover no target, and probes dominated on an identical coverage set by a cheaper/cleaner probe, are removed with a certificate: the optimum is unchanged.
* **Coverage-aware selection.** A pure top-`k` list can pick redundant alternatives and leave a target uncovered. The selector mixes learned importance with the clinical weight of newly covered targets, then repairs uncovered targets by swaps.

On held-out panels the gradient-boosted ranker reaches Pearson 0.592 and Spearman 0.516 against exact importance labels; an ablation trained on binary optimal-panel labels scores 0.581 / 0.498, so Boltzmann smoothing improves rank correlation without changing the 60%-retention panel. At 60% retention (8.2 probes on average) the compressed exact optimum still equals the full optimum on 83.3% of test panels, with mean `Q` gap 4.25 and 99.65% coverage. At 40% retention the exact rate is 66.7% — the honest trade-off: aggressive compression is a speed/quality knob, not a free lunch.

### 5. Hybrid pipeline

```
raw probes
   │  exact kernel + learned ranker + coverage-aware selection
   ▼
compressed candidate set
   │  chromosome decomposition (all cover edges are same-chromosome)
   ▼
per-chromosome QUBO blocks  ──►  QAOA / annealer / emulator
   │  Lagrangian coordination for the global budget
   ▼
classical repair + exact verification on small blocks
   ▼
validated panel
```

The decomposition is exact for the coverage graph because every cover edge lies on one chromosome. The budget couples the blocks, so a Lagrangian multiplier coordinates them; the multiplier is positive at `B = 100`, confirming that the budget is binding. The classical exact solver remains the verification backbone: quantum and AI components are accepted only if they survive the same evaluator and validator as the exact baseline.

### 6. Resource estimates

For the official instance the QUBO has 72 logical variables (65 covering probes + 7 slack bits). Chromosome blocks are small: the `chr5` block has 10 qubits and is solved exactly by a `p = 1` statevector QAOA. The general multi-coverer encoding adds one-hot variables per target, so the variable count grows as `n_probes + Σ_t (k_t + 1) + slack`.

Phase II will use statevector simulation for blocks up to ~24 qubits, shot-based sampling and hardware/emulator runs beyond that, and will report circuit depth and shot counts per block. Scaling projections come from measured block sizes, not an unqualified “quantum advantage” claim.

### 7. Preliminary evidence

| Claim | Evidence |
|---|---|
| Objective is correct | Published benchmark reproduced: `7529.5887` vs `7529.6` |
| Exact optimum on the track instance | `Q = 2861.9212`, cost 100, 48 probes, 63/80 targets, 80.804% |
| Coverage hedge | `Q = 3120.0543`, 87.5% weighted coverage, cost 100 |
| General multi-coverer QUBO | Exact to machine precision on exhaustive small-instance checks |
| Exact classical scaling | 200 / 500 / 1,000-target instances solved exactly in 0.02 / 0.21 / 1.8 s |
| AI transfer | Held-out Pearson 0.592, Spearman 0.516 |
| AI compression | 60% retention: 83.3% exact, mean `Q` gap 4.25, 99.65% coverage |
| Quantum demonstrator (official block) | `chr5` 10-qubit QAOA (`p = 1`) finds the block ground state |
| Quantum demonstrator (general QUBO) | 10-qubit QAOA finds the ground state of a multi-coverer QUBO; decoded `Q = 19.594` matches the exact optimum |
| Reproducibility | 57 automated tests; independent validator recomputes every KPI from raw CSVs |

General scaling experiments (20 / 50 / 100 targets, 2–4 coverers per target) are in the repository. On the 50-target / 91-probe instance, AI-pruned search found a better panel than full simulated annealing (`Q = 695.63` vs `734.37`); on the 100-target / 191-probe instance it landed within 1.5% of the full search `Q` while evaluating half the candidate probes. Wall-clock timings are device-dependent and are not used as a claim. The point is not that 72 variables demonstrate quantum advantage; it is that the verification backbone, the general formulation, and the AI reduction layer already exist and can be measured.

## Novelty, Scalability & Expected Impact

### Novelty

The contribution is not “QAOA on a small graph”. It is a **verification-first hybrid pipeline** with three specific ideas:

1. **Exact structural reduction plus a published-benchmark certificate.** The objective is reconstructed and validated to four decimals before optimisation, making every later claim auditable.
2. **General multi-coverer QUBO with exact auxiliary encoding.** One-hot coverage-count variables make the non-linear reward and shaping terms exact, so the formulation stays correct when the cover matrix is not one-coverer — the regime real panels live in.
3. **Learned, certificate-backed instance reduction.** A ranker trained on exact small-panel labels prunes candidates, while an exact kernel removes provably irrelevant probes. AI is not a substitute for correctness; it makes the quantum subproblem small enough to be meaningful, with the classical optimum as the acceptance test.

Typical QUBO panel formulations assume one-coverer targets, approximate the non-linear coverage terms with penalties, and prune candidates by heuristic scores. This pipeline removes all three shortcuts, and each removal is checked against the official evaluator rather than asserted.

### Scalability

The exact DP is polynomial in budget and probes and already handles 1,000 targets / 1,300 probes. That is the classical ceiling, and it is intentional: it defines the ground truth. Beyond it the general QUBO is NP-hard, which is where the hybrid path matters. The route is: exact kernel and learned ranker reduce the candidate set; chromosome decomposition produces small blocks; QAOA/annealing samples each block; Lagrangian coordination handles the global budget; classical repair and exact verification close the loop. Each step is measurable against the exact solver wherever exactness is still available.

### Expected impact

At a fixed sequencing budget, better panel design means more clinically weighted targets covered and fewer risky probes (off-target, GC, Tm). On the official instance the Q-optimal panel covers 80.804% of clinical weight at cost 100; the coverage-optimal hedge reaches 87.5%. The same pipeline generalises to other assay-design problems where a budget couples many small, structured subproblems. For Sidra Medicine the value is a faster, auditable design loop: propose a panel, verify every KPI, and quantify the coverage/risk trade-off before ordering probes.

## References

1. QIC-2026 Clinical Gene Panel Design track brief and template, Sidra Medicine / Aqora.
2. Farhi, Goldstone, Gutmann, “A Quantum Approximate Optimization Algorithm,” arXiv:1411.4028.
3. Lucas, “Ising formulations of many NP problems,” Frontiers in Physics, 2014.
4. Glover, Kochenberger, Du, “Quantum Bridge Analytics I,” 2019.
5. Kochenberger et al., “The unconstrained binary quadratic programming problem: a survey,” 2014.
