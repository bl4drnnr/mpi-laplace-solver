# MPI Laplace Solver

Parallel MPI solver for 2D Laplace equation using Jacobi iteration with domain decomposition. Implements domain decomposition with halo exchange, achieving 10.5x speedup on 24 processes. Includes performance analysis, visualization, and benchmarks for grid sizes up to 1024x1024 on PLGrid HPC cluster.

## Table of Contents

- [Problem Description](#problem-description)
- [Implementation](#implementation)
  - [Sequential Baseline](#sequential-baseline)
  - [Parallel MPI Implementation](#parallel-mpi-implementation)
- [Results](#results)
  - [Sequential Performance](#sequential-performance)
  - [Parallel Performance](#parallel-performance)
  - [Performance Metrics](#performance-metrics)
  - [Solution Verification](#solution-verification)
- [Analysis](#analysis)
  - [Scalability Characteristics](#scalability-characteristics)
  - [Super-Linear Speedup Phenomenon](#super-linear-speedup-phenomenon)
  - [Communication Overhead Analysis](#communication-overhead-analysis)
  - [Convergence Behavior](#convergence-behavior)
  - [Impact of Problem Size](#impact-of-problem-size)
  - [Cache Effects](#cache-effects)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Requirements](#requirements)
- [Technical Details](#technical-details)
- [Performance Summary](#performance-summary)
- [References](#references)

## Problem Description

This project solves the 2D Laplace equation for electrostatic potential distribution:

$$\nabla^2 V = \frac{\partial^2 V}{\partial x^2} + \frac{\partial^2 V}{\partial y^2} = 0$$

**Physical setup:**
- Square computational domain with inner square conductor at fixed potential $V_0 = 100V$
- Outer boundary grounded at $V = 0V$
- Inner conductor occupies 30% of domain size (centered)

**Numerical method:**
- Finite Difference Method (FDM) with 5-point stencil
- Jacobi iterative solver
- Convergence criterion: $\|V^{(n+1)} - V^{(n)}\|_\infty < 10^{-6}$

## Implementation

### Sequential Baseline

The sequential implementation uses vectorized NumPy operations for the Jacobi update:

```python
V_new[1:-1, 1:-1] = 0.25 * (V[2:, 1:-1] + V[:-2, 1:-1] +
                             V[1:-1, 2:] + V[1:-1, :-2])
```

This vectorization provides 100-1000x speedup compared to nested Python loops. For N=512 (123,211 iterations required), the difference is:
- Nested loops: approximately 34 hours
- Vectorized: 94 seconds

### Parallel MPI Implementation

**Domain decomposition:**
- 2D Cartesian process topology via `MPI_Cart_create`
- Grid divided into rectangular subdomains with automatic load balancing
- Each process maintains local subdomain plus halo layers (ghost cells)

**Communication pattern:**
- Halo exchange after each iteration with 4 neighbors (North, South, East, West)
- Uses `MPI_Sendrecv` for simultaneous send/receive operations
- Global convergence check via `MPI_Allreduce` with MAX operation

**Key functions:**
- `create_cartesian_topology()` - 2D process grid setup
- `decompose_domain()` - Local subdomain calculation
- `exchange_halo()` - Boundary synchronization
- `jacobi_iteration_local()` - Local Jacobi update
- `gather_global_solution()` - Result collection

## Results

### Sequential Performance

| Grid Size | Iterations | Time (s) | Converged |
|-----------|-----------|----------|-----------|
| 128x128   | 10,319    | 0.63     | Yes       |
| 256x256   | 36,025    | 7.36     | Yes       |
| 512x512   | 123,211   | 94.02    | Yes       |
| 1024x1024 | 200,000   | 664.52   | No        |

### Parallel Performance

All parallel experiments used T(1) from PLGrid as baseline (different hardware than sequential runs).

**Grid: 128x128**

| P  | T(P) [s] | S(P)  | E(P)   |
|----|----------|-------|--------|
| 1  | 1.81     | 1.00  | 100%   |
| 2  | 1.52     | 1.19  | 60%    |
| 8  | 1.67     | 1.08  | 14%    |
| 48 | 2.59     | 0.70  | 1.5%   |

**Grid: 256x256**

| P  | T(P) [s] | S(P)  | E(P)   |
|----|----------|-------|--------|
| 1  | 20.48    | 1.00  | 100%   |
| 2  | 11.73    | 1.75  | 87%    |
| 8  | 7.12     | 2.88  | 36%    |
| 48 | 9.94     | 2.06  | 4.3%   |

**Grid: 512x512**

| P  | T(P) [s] | S(P)  | E(P)   |
|----|----------|-------|--------|
| 1  | 344.45   | 1.00  | 100%   |
| 2  | 251.85   | 1.37  | 68%    |
| 4  | 76.99    | 4.47  | 112%   |
| 8  | 47.90    | 7.19  | 90%    |
| 16 | 34.99    | 9.84  | 62%    |
| 24 | 32.94    | 10.46 | 44%    |
| 48 | 35.48    | 9.71  | 20%    |

### Performance Metrics

**Speedup:** $S(P) = T(1) / T(P)$

![Speedup Analysis](figures/speedup_analysis.png)

Key observations:
- N=512 achieves peak speedup of 10.46x at P=24
- N=256 peaks at 2.88x with P=8
- N=128 shows minimal speedup (max 1.19x at P=2)
- Larger problems scale better due to higher computation-to-communication ratio

**Efficiency:** $E(P) = S(P) / P$

![Efficiency Analysis](figures/efficiency_analysis.png)

Key observations:
- N=512 at P=4 shows super-linear speedup (112% efficiency) due to cache effects
- Smaller subdomains fit better in CPU cache hierarchy
- Efficiency decreases with P as communication overhead grows
- N=512 maintains 20% efficiency at P=48, demonstrating reasonable strong scaling

**Karp-Flatt Metric:** $f(P) = \frac{1/S(P) - 1/P}{1 - 1/P}$

![Karp-Flatt Analysis](figures/karp_flatt_analysis.png)

Key observations:
- N=512: f(P) approximately 0.016-0.084 (1.6-8.4% sequential fraction)
- N=256: f(P) approximately 0.145-0.475 (growing overhead)
- N=128: f(P) > 0.68 (overhead dominates)
- Lower f(P) indicates better parallelization

**Strong Scaling**

![Strong Scaling](figures/strong_scaling.png)

Execution time decreases with P for N=512 and N=256 up to optimal process counts. N=128 shows execution time increasing after P=4 due to communication overhead exceeding computational benefit.

**Combined Performance Analysis**

![Performance Analysis Combined](figures/performance_analysis_combined.png)

Three-panel view showing speedup, efficiency, and Karp-Flatt metrics across all grid sizes and process counts.

### Solution Verification

**Electrostatic Potential Distribution:**

![Heatmap](figures/heatmap_N256.png)

Smooth potential gradient from inner conductor (V=100, white/yellow) to grounded outer boundary (V=0, black/dark).

**3D Surface Visualization:**

![3D Surface](figures/surface3d_N256.png)

Mesa-like structure showing flat plateau at V=100, smooth decay, and flat base at V=0.

**Equipotential Lines:**

![Contour](figures/contour_N256.png)

Concentric contours demonstrate smooth potential decay and proper boundary condition enforcement.

**Cross-Sections:**

![Cross Sections](figures/cross_sections_N256.png)

Horizontal and vertical cross-sections through domain center show smooth, symmetric potential profiles without numerical oscillations.

**Sequential vs Parallel Comparison:**

Maximum absolute difference between sequential and parallel (P=1) solutions: 0.0 (identical to machine precision). This validates correctness of the MPI implementation.

## Analysis

### Scalability Characteristics

**N=512 (Best Performance):**

The 512x512 grid demonstrates strong scaling behavior up to 24 processes. At P=4, each process handles a 256x256 subdomain, which represents approximately 65,536 interior points. The computation-to-communication ratio remains favorable because the halo exchange (4 boundaries of length 256) transfers only 1,024 values per iteration, while 65,536 points are computed. This gives a ratio of approximately 64:1 computation to communication.

As P increases to 24, subdomain size decreases to approximately 107x107 per process, reducing the ratio to approximately 27:1. The degradation in efficiency from 112% at P=4 to 44% at P=24 reflects this shift, but the absolute speedup continues to improve up to P=24 because communication costs remain small relative to computation.

Beyond P=24, the trend reverses. At P=48, subdomain size drops to approximately 75x75, and the speedup actually decreases from 10.46x to 9.71x. This indicates that communication overhead has grown to exceed the benefit of additional parallelism. The optimal configuration for N=512 falls between P=16 and P=24, where the balance between parallelism and communication cost is maximized.

**N=256 (Moderate Performance):**

The 256x256 grid shows fundamentally different scaling characteristics. At P=8, each process handles only 91x91 points (approximately 8,281 interior points), with halo boundaries totaling approximately 364 values. This gives a computation-to-communication ratio of approximately 23:1, already lower than N=512 at its optimal point.

The peak speedup of 2.88x at P=8 represents only 36% of ideal speedup, indicating that one-third of potential performance is lost to overhead. Beyond P=8, the situation worsens rapidly. At P=16, subdomains shrink to 64x64, and the ratio drops to approximately 16:1. At P=48, each process handles only 37x37 points with a ratio of approximately 9:1, resulting in efficiency below 5%.

The rapid degradation occurs because the fixed iteration count (36,025 iterations) means that communication overhead is repeated tens of thousands of times. Even though individual halo exchanges are fast, their cumulative cost becomes substantial when the computation per exchange is small.

**N=128 (Poor Performance):**

The 128x128 grid exhibits pathological scaling behavior. At P=2, each process handles 128x64 or 64x128 subdomains (approximately 8,192 interior points), with boundaries of length 128 or 64. The computation-to-communication ratio is only approximately 16:1. The measured speedup of 1.19x indicates that 81% of potential parallel performance is lost to overhead.

At P=8, subdomain size drops to approximately 45x45 (approximately 2,025 interior points), with boundaries totaling approximately 180 values. The ratio falls to approximately 11:1, and speedup degrades to 1.08x. At P=16 and beyond, speedup falls below 1.0, meaning the parallel version is actually slower than sequential execution. This occurs because communication time exceeds computation time: the cost of exchanging halo values and performing global reductions overwhelms the benefit of distributing work.

The 10,319 required iterations amplify this problem. Each iteration incurs 4 halo exchanges plus one global reduction, creating approximately 51,595 communication events. When individual communication latency (typically 1-10 microseconds) multiplied by this count exceeds computation time (which has been divided by P), parallel execution becomes counterproductive.

### Super-Linear Speedup Phenomenon

The 112% efficiency observed for N=512 at P=4 appears to violate basic parallel computing principles but has a physical explanation rooted in memory hierarchy. The P=1 case requires a working set of 344x344 values (approximately 118,336 double-precision floats, or 947 KB). Modern CPUs typically have L2 caches of 256-512 KB and L3 caches of 8-32 MB per core.

At P=1, the working set exceeds L2 cache capacity, forcing frequent L3 cache accesses or even main memory accesses. L2 cache latency is typically 10-20 cycles, while L3 is 40-75 cycles and main memory is 200+ cycles. The Jacobi iteration performs 5 memory reads and 1 write per point, meaning cache misses significantly impact performance.

At P=4, each process works with approximately 172x172 values (approximately 29,584 floats, or 237 KB). This fits comfortably in L2 cache, eliminating most L3 and memory accesses. The speedup from improved cache behavior (estimated 2-3x for this cache size difference) combines with the ideal 4x parallelism speedup, but memory bandwidth contention at P=1 actually reduces the baseline performance, making the P=4 case appear even faster by comparison.

This effect is characteristic of memory-bound problems rather than compute-bound problems. The Jacobi iteration is extremely simple arithmetic (4 additions, 1 multiplication), so memory access time dominates. When cache behavior improves dramatically, the speedup can exceed the number of processors.

The effect diminishes at higher P because subdomains become so small that cache behavior improvements plateau, while communication overhead begins to dominate. At P=8, subdomain size is 128x128 (131 KB), still in L2 cache, but now 8 processes share memory bandwidth and communication overhead becomes measurable, reducing efficiency to 90%.

### Communication Overhead Analysis

Communication overhead in this implementation has three components: halo exchange latency, halo exchange bandwidth, and global reduction cost.

**Halo Exchange Latency:**

Each halo exchange involves 4 `MPI_Sendrecv` calls (North, South, East, West). MPI latency (the fixed cost of initiating communication) is typically 1-10 microseconds for shared memory, 10-100 microseconds for InfiniBand networks. With 123,211 iterations for N=512, total latency overhead is:

$T_{latency} = 4 \times 123211 \times \tau_{latency} = 492844 \times \tau_{latency}$

For $\tau_{latency} = 5 \mu s$, this totals approximately 2.5 seconds, which is 7% of the P=1 execution time (344 seconds). This percentage increases as P grows because computation time decreases while latency overhead remains constant.

**Halo Exchange Bandwidth:**

The volume of data transferred per iteration depends on subdomain boundary length. For N=512 at P=4, boundaries are approximately 256 values (2 KB as doubles). Network bandwidth on modern HPC systems is typically 10-100 GB/s. For 2 KB per exchange:

$T_{bandwidth} = \frac{4 \times 123211 \times 2KB}{Bandwidth}$

For 50 GB/s bandwidth, this is approximately 0.02 seconds, which is negligible. Bandwidth only becomes limiting at very high P or very large N.

**Global Reduction:**

Each iteration requires one `MPI_Allreduce(MAX)` to check global convergence. This operation has logarithmic complexity $O(\log P)$ with latency $\alpha$ and bandwidth $\beta$:

$T_{reduce} = \alpha \log P + \beta \frac{DataSize}{Bandwidth}$

For a single double (8 bytes) and P=24:

$T_{reduce} \approx 5 \mu s \times \log_2(24) + 8B / 50GB/s \approx 23 \mu s$

Over 123,211 iterations, this totals approximately 2.8 seconds. Combined with halo exchange latency, communication overhead at P=24 is approximately 5-10 seconds, explaining why execution time (32.94s) is higher than the ideal 344.45/24 = 14.4s.

**Scaling Implications:**

For N=128 at P=48, boundaries are only approximately 19 values (152 bytes), but latency overhead remains the same. With 10,319 iterations, communication time is:

$T_{comm} \approx 4 \times 10319 \times 5 \mu s \approx 0.21 seconds$

Meanwhile, computation time at P=48 is approximately 1.81/48 = 0.038 seconds ideally. Communication overhead (0.21s) exceeds computation time by 5.5x, explaining the speedup of 0.70 (slowdown).

This analysis reveals that latency, not bandwidth, limits scaling for these problem sizes. Network bandwidth is underutilized, but the fixed cost of initiating communication dominates when computation per exchange is small.

### Convergence Behavior

The Jacobi method converges when the maximum change between iterations falls below tolerance. Convergence rate is determined by the spectral radius of the iteration matrix, which depends on grid spacing but not on how the grid is distributed across processes. Therefore, all process counts require identical iteration counts for the same grid size.

This property has important implications: the iteration count grows as $O(N^2)$ for the Laplace equation with Dirichlet boundaries. Empirically:
- N=128 requires 10,319 iterations
- N=256 requires 36,025 iterations (approximately 3.5x increase for 2x N)
- N=512 requires 123,211 iterations (approximately 3.4x increase for 2x N)

The quadratic growth means that doubling grid size increases both computation per iteration (4x more points) and iteration count (approximately 3.5x), resulting in 14x total work. This explains why N=1024 did not converge within 200,000 iterations: extrapolating the trend suggests approximately 430,000 iterations would be needed.

The iteration-independent convergence rate also means that communication overhead compounds linearly with problem size for fixed P. If N doubles, iteration count increases 3.5x, and communication events increase 3.5x, making the absolute time spent in communication grow rapidly even as the percentage may remain constant.

### Impact of Problem Size

The relationship between problem size N, process count P, and performance follows predictable patterns based on the computation-to-communication ratio:

**Subdomain size:** $n_{local} \approx N / \sqrt{P}$ (for square subdomains)

**Computation per iteration:** $O(n_{local}^2) = O(N^2 / P)$

**Communication per iteration:** $O(4 \times n_{local}) = O(N / \sqrt{P})$

**Ratio:** $\frac{Computation}{Communication} = \frac{N^2/P}{N/\sqrt{P}} = \frac{N}{\sqrt{P}}$

This ratio explains observed scaling:
- N=512, P=4: Ratio = 512/2 = 256 (excellent scaling)
- N=512, P=24: Ratio = 512/4.9 = 104 (good scaling)
- N=256, P=8: Ratio = 256/2.8 = 91 (moderate scaling)
- N=128, P=16: Ratio = 128/4 = 32 (poor scaling)

When this ratio falls below approximately 50, efficiency drops below 50%. When it falls below approximately 20, speedup becomes sublinear. The threshold varies by hardware, but the relationship is consistent: doubling N improves the ratio by 2x, while doubling P worsens it by 1.4x (square root).

This analysis suggests optimal configurations:
- For maximum speedup: Use largest N feasible, increase P until efficiency drops below acceptable threshold
- For best efficiency: Use P such that $N/\sqrt{P} > 100$
- For N=512: P<=32 maintains ratio >90
- For N=256: P<=8 maintains ratio >90
- For N=128: P<=2 maintains ratio >90

### Cache Effects

The super-linear speedup at N=512, P=4 demonstrates cache hierarchy impact. Modern CPUs have multi-level caches with vastly different access times:

**Cache Hierarchy (typical x86-64):**
- L1 data cache: 32-64 KB per core, 4-5 cycles latency
- L2 cache: 256-512 KB per core, 12-20 cycles latency
- L3 cache: 8-32 MB shared, 40-75 cycles latency
- Main memory: GB-scale, 200-300 cycles latency

The Jacobi iteration working set includes:
- Input array V: $N^2 \times 8$ bytes (for double precision)
- Output array V_new: $N^2 \times 8$ bytes
- Mask array: $N^2 \times 1$ byte
- Total: approximately $17 \times N^2$ bytes

For N=512, P=1: Working set = 17 × 262,144 = 4.46 MB (exceeds typical L2, fits in L3)

For N=512, P=4: Working set per process = 17 × 65,536 = 1.11 MB (borderline L2/L3)

For N=512, P=8: Working set per process = 17 × 32,768 = 557 KB (fits in L2 on some processors)

When working set fits in L2, memory access latency drops from approximately 50 cycles (L3) to approximately 15 cycles (L2), providing approximately 3.3x speedup on memory-bound code. This is separate from parallelism speedup.

The Jacobi iteration arithmetic intensity (operations per byte) is low:
- 5 loads + 1 store = 48 bytes transferred
- 4 additions + 1 multiplication = 5 flops
- Arithmetic intensity = 5/48 = 0.104 flops/byte

For comparison, matrix multiplication achieves 0.125-8.0 flops/byte depending on blocking. The low intensity means the Jacobi method is memory bandwidth limited, making cache effects particularly significant.

At P=4, the combination of 4x parallelism and approximately 2x cache speedup yields approximately 8x total speedup, but memory bandwidth contention at P=1 reduces baseline performance, resulting in observed 4.47x speedup (112% efficiency).

## Project Structure

```
.
|-- 1_sequential_jacobi_solver.ipynb      # Sequential baseline
|-- 3_visualization.ipynb                  # Solution visualization
|-- 4_performance_analysis.ipynb           # Performance metrics
|-- mikhail_bahdashych_laplace_mpi.py     # MPI implementation
|-- run_laplace_plgrid.sh                 # SLURM batch script
|-- results/
|   |-- sequential_timing.json
|   |-- sequential_solution_N*.npy
|   |-- performance_metrics.json
|-- plgrid_results/
|   |-- parallel_N*_P*.json
|-- figures/
    |-- speedup_analysis.png
    |-- efficiency_analysis.png
    |-- karp_flatt_analysis.png
    |-- performance_analysis_combined.png
    |-- strong_scaling.png
    |-- heatmap_N256.png
    |-- surface3d_N256.png
    |-- contour_N256.png
    |-- cross_sections_N256.png
```

## Usage

### Sequential Baseline

```bash
uv run jupyter notebook
# Run: 1_sequential_jacobi_solver.ipynb
```

Generates sequential timing data and solution arrays for N=128, 256, 512, 1024.

### Parallel Execution (Local)

```bash
uv run mpiexec -n 4 python mikhail_bahdashych_laplace_mpi.py 512 output.json
```

Arguments:
- `-n 4`: Number of MPI processes
- `512`: Grid size (NxN)
- `output.json`: Output file for timing results

### Parallel Execution (HPC Cluster)

```bash
sbatch run_laplace_plgrid.sh
```

SLURM script executes experiments for:
- Grid sizes: 128, 256, 512, 1024
- Process counts: 1, 2, 4, 8, 16, 24, 32, 48

Results saved to `plgrid_results/parallel_N{N}_P{P}.json`

### Visualization

```bash
uv run jupyter notebook
# Run: 3_visualization.ipynb
```

Generates:
- Heatmaps, 3D surface plots, contour plots
- Cross-sectional profiles
- Sequential vs parallel comparison

### Performance Analysis

```bash
uv run jupyter notebook
# Run: 4_performance_analysis.ipynb
```

Generates:
- Speedup, efficiency, and Karp-Flatt curves
- Strong scaling plots
- Performance summary tables
- Combined multi-panel figures

## Requirements

```
python >= 3.8
numpy >= 1.20
mpi4py >= 3.1
matplotlib >= 3.3
```

For HPC execution:
- MPI implementation (OpenMPI, MPICH, or Intel MPI)
- SLURM workload manager (for batch jobs)

## Technical Details

### Boundary Conditions

- Outer boundary: Dirichlet (V = 0)
- Inner conductor: Dirichlet (V = 100)
- Boundary values remain fixed throughout iteration

### Convergence Criterion

Maximum absolute difference between successive iterations:

$$\max|V^{(n+1)} - V^{(n)}| < 10^{-6}$$

### MPI Topology

2D Cartesian topology with periodic=False:
- Automatic process grid dimensions via `MPI_Dims_create`
- Neighbor lookup via `MPI_Cart_shift`
- Coordinates via `MPI_Cart_coords`

### Load Balancing

Domain decomposition accounts for remainders when N is not evenly divisible by process grid dimensions. Some processes receive +1 row or column to distribute work evenly.

### Halo Exchange Implementation

```python
send_buf = np.ascontiguousarray(V_local[1, :])
recv_buf = np.empty_like(send_buf)
comm_cart.Sendrecv(send_buf, dest=north_rank, sendtag=0,
                   recvbuf=recv_buf, source=north_rank, recvtag=1)
V_local[0, :] = recv_buf
```

Uses `np.ascontiguousarray()` to ensure memory layout compatibility with MPI requirements.

## Performance Summary

### Best Configuration

N=512, P=24:
- Speedup: 10.46x
- Efficiency: 43.6%
- Execution time: 32.94s (vs 344.45s for P=1)
- Karp-Flatt: 0.056 (5.6% sequential fraction)

### Recommended Process Counts

- N=128: P <= 2 (communication overhead dominates beyond)
- N=256: P <= 8 (peak efficiency at P=2-4)
- N=512: P <= 24 (good efficiency maintained)
- N=1024: P >= 16 (requires larger P to converge in reasonable time)

### Limitations

- Small grids (N < 256) scale poorly due to high communication overhead
- Very large process counts (P > 32) show diminishing returns
- Convergence time grows as $O(N^2)$, limiting practical grid sizes
- Cache effects can produce super-linear speedup, complicating performance prediction

## References

Implementation based on:
- Jacobi iterative method for Laplace equation
- Domain decomposition parallel strategy
- MPI-2 standard (Cartesian topology, non-blocking communication)
- Strong scaling analysis methodology
- Karp-Flatt metric for parallel performance characterization

## Hardware Details

**Sequential runs:** Local machine (single-core performance optimized)

**Parallel runs:** PLGrid HPC cluster (ares/athena nodes, multi-core optimized)

Note: Performance comparisons use P=1 on PLGrid as baseline for parallel runs to ensure consistent hardware conditions.
