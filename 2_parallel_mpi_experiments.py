#!/usr/bin/env python3
"""
Parallel MPI Jacobi Solver for 2D Laplace Equation

This script implements a parallel version of the Laplace equation solver
using MPI domain decomposition with halo exchange.

Usage:
    mpiexec -n <num_processes> python3 2_parallel_mpi_experiments.py <grid_size> [output_file]

Example:
    mpiexec -n 4 python3 2_parallel_mpi_experiments.py 512 results/parallel_N512_P4.json
"""

from mpi4py import MPI
import numpy as np
import sys
import json
from pathlib import Path

# MPI initialization
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def initialize_grid(N, V0, inner_ratio=0.3):
    """
    Initialize the full potential grid with boundary conditions (rank 0 only).

    Parameters:
    -----------
    N : int
        Grid size (N x N)
    V0 : float
        Potential of inner conductor
    inner_ratio : float
        Size of inner conductor relative to domain

    Returns:
    --------
    V : ndarray
        Initial potential grid
    mask : ndarray (bool)
        Mask indicating boundary points
    """
    V = np.zeros((N, N), dtype=np.float64)
    mask = np.zeros((N, N), dtype=bool)

    # Outer boundary (V = 0, already initialized)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True

    # Inner conductor
    inner_size = int(N * inner_ratio)
    inner_start = (N - inner_size) // 2
    inner_end = inner_start + inner_size

    # Set inner conductor edges to V0
    V[inner_start, inner_start:inner_end] = V0
    mask[inner_start, inner_start:inner_end] = True

    V[inner_end-1, inner_start:inner_end] = V0
    mask[inner_end-1, inner_start:inner_end] = True

    V[inner_start:inner_end, inner_start] = V0
    mask[inner_start:inner_end, inner_start] = True

    V[inner_start:inner_end, inner_end-1] = V0
    mask[inner_start:inner_end, inner_end-1] = True

    return V, mask


def create_cartesian_topology(size):
    """
    Create 2D Cartesian topology for MPI processes.

    Tries to create a square-like arrangement (e.g., 4->2x2, 9->3x3).
    For non-perfect squares, creates a rectangular arrangement.

    Parameters:
    -----------
    size : int
        Number of MPI processes

    Returns:
    --------
    dims : list
        [rows, cols] process grid dimensions
    comm_cart : MPI.Cartcomm
        Cartesian communicator
    coords : tuple
        (row, col) coordinates of this process
    """
    # Find optimal process grid dimensions
    # Try to make it as square as possible
    dims = MPI.Compute_dims(size, 2)

    # Create 2D Cartesian communicator
    # periods=[False, False] means no wraparound
    comm_cart = comm.Create_cart(dims=dims, periods=[False, False], reorder=True)

    # Get coordinates of this process
    coords = comm_cart.Get_coords(rank)

    return dims, comm_cart, coords


def decompose_domain(N, dims, coords):
    """
    Decompose the global domain among processes.

    Each process gets a rectangular subdomain with halo layers for neighbor communication.

    Parameters:
    -----------
    N : int
        Global grid size
    dims : list
        [rows, cols] process grid dimensions
    coords : tuple
        (row, col) coordinates of this process

    Returns:
    --------
    local_shape : tuple
        (rows, cols) shape of local subdomain (without halo)
    global_start : tuple
        (i_start, j_start) starting indices in global grid
    """
    proc_rows, proc_cols = dims
    my_row, my_col = coords

    # Divide rows among process rows
    base_rows = N // proc_rows
    extra_rows = N % proc_rows

    if my_row < extra_rows:
        local_rows = base_rows + 1
        row_start = my_row * local_rows
    else:
        local_rows = base_rows
        row_start = my_row * base_rows + extra_rows

    # Divide columns among process columns
    base_cols = N // proc_cols
    extra_cols = N % proc_cols

    if my_col < extra_cols:
        local_cols = base_cols + 1
        col_start = my_col * local_cols
    else:
        local_cols = base_cols
        col_start = my_col * base_cols + extra_cols

    return (local_rows, local_cols), (row_start, col_start)


def distribute_grid(V_global, mask_global, N, dims, coords, comm_cart):
    """
    Distribute global grid to local subdomains with halo layers.

    Parameters:
    -----------
    V_global : ndarray or None
        Global potential grid (only valid on rank 0)
    mask_global : ndarray or None
        Global boundary mask (only valid on rank 0)
    N : int
        Global grid size
    dims : list
        Process grid dimensions
    coords : tuple
        This process coordinates
    comm_cart : MPI.Cartcomm
        Cartesian communicator

    Returns:
    --------
    V_local : ndarray
        Local subdomain with halo (shape: local_rows+2 x local_cols+2)
    mask_local : ndarray
        Local boundary mask with halo
    local_shape : tuple
        Shape without halo
    global_start : tuple
        Starting indices in global grid
    """
    local_shape, global_start = decompose_domain(N, dims, coords)
    local_rows, local_cols = local_shape
    row_start, col_start = global_start

    # Allocate local arrays with halo (add 1 on each side)
    V_local = np.zeros((local_rows + 2, local_cols + 2), dtype=np.float64)
    mask_local = np.zeros((local_rows + 2, local_cols + 2), dtype=bool)

    # Extract local portion from global grid
    if rank == 0:
        # Rank 0 distributes data to all processes
        for p in range(size):
            p_coords = comm_cart.Get_coords(p)
            p_local_shape, p_global_start = decompose_domain(N, dims, p_coords)
            p_rows, p_cols = p_local_shape
            p_row_start, p_col_start = p_global_start

            # Extract subdomain (without halo)
            V_sub = V_global[p_row_start:p_row_start+p_rows,
                            p_col_start:p_col_start+p_cols].copy()
            mask_sub = mask_global[p_row_start:p_row_start+p_rows,
                                  p_col_start:p_col_start+p_cols].copy()

            if p == 0:
                # Rank 0 keeps its own data
                V_local[1:-1, 1:-1] = V_sub
                mask_local[1:-1, 1:-1] = mask_sub
            else:
                # Send to other processes
                comm.send(V_sub, dest=p, tag=0)
                comm.send(mask_sub, dest=p, tag=1)
    else:
        # Other processes receive their subdomain
        V_sub = comm.recv(source=0, tag=0)
        mask_sub = comm.recv(source=0, tag=1)
        V_local[1:-1, 1:-1] = V_sub
        mask_local[1:-1, 1:-1] = mask_sub

    return V_local, mask_local, local_shape, global_start


def exchange_halo(V_local, comm_cart, dims, coords):
    """
    Exchange halo layers with neighboring processes.

    Parameters:
    -----------
    V_local : ndarray
        Local subdomain with halo
    comm_cart : MPI.Cartcomm
        Cartesian communicator
    dims : list
        Process grid dimensions
    coords : tuple
        This process coordinates
    """
    my_row, my_col = coords
    proc_rows, proc_cols = dims

    # Exchange with North/South neighbors (vertical exchange)
    if my_row > 0:  # Has North neighbor
        north_rank = comm_cart.Get_cart_rank([my_row - 1, my_col])
        # Send my first row, receive into halo
        send_buf = np.ascontiguousarray(V_local[1, :])
        recv_buf = np.empty_like(send_buf)
        comm_cart.Sendrecv(send_buf, dest=north_rank, sendtag=0,
                          recvbuf=recv_buf, source=north_rank, recvtag=1)
        V_local[0, :] = recv_buf

    if my_row < proc_rows - 1:  # Has South neighbor
        south_rank = comm_cart.Get_cart_rank([my_row + 1, my_col])
        # Send my last row, receive into halo
        send_buf = np.ascontiguousarray(V_local[-2, :])
        recv_buf = np.empty_like(send_buf)
        comm_cart.Sendrecv(send_buf, dest=south_rank, sendtag=1,
                          recvbuf=recv_buf, source=south_rank, recvtag=0)
        V_local[-1, :] = recv_buf

    # Exchange with West/East neighbors (horizontal exchange)
    if my_col > 0:  # Has West neighbor
        west_rank = comm_cart.Get_cart_rank([my_row, my_col - 1])
        # Send my first column, receive into halo
        send_buf = np.ascontiguousarray(V_local[:, 1])
        recv_buf = np.empty_like(send_buf)
        comm_cart.Sendrecv(send_buf, dest=west_rank, sendtag=2,
                          recvbuf=recv_buf, source=west_rank, recvtag=3)
        V_local[:, 0] = recv_buf

    if my_col < proc_cols - 1:  # Has East neighbor
        east_rank = comm_cart.Get_cart_rank([my_row, my_col + 1])
        # Send my last column, receive into halo
        send_buf = np.ascontiguousarray(V_local[:, -2])
        recv_buf = np.empty_like(send_buf)
        comm_cart.Sendrecv(send_buf, dest=east_rank, sendtag=3,
                          recvbuf=recv_buf, source=east_rank, recvtag=2)
        V_local[:, -1] = recv_buf


def jacobi_iteration_local(V_local, mask_local):
    """
    Perform one Jacobi iteration on local subdomain (VECTORIZED).

    Parameters:
    -----------
    V_local : ndarray
        Local subdomain with halo
    mask_local : ndarray
        Local boundary mask

    Returns:
    --------
    V_new : ndarray
        Updated local subdomain
    """
    V_new = V_local.copy()

    # Vectorized 5-point stencil update for interior points
    # V_local has shape (local_rows+2, local_cols+2)
    # Interior is [1:-1, 1:-1]
    V_new[1:-1, 1:-1] = 0.25 * (
        V_local[2:, 1:-1] +    # i+1, j
        V_local[:-2, 1:-1] +   # i-1, j
        V_local[1:-1, 2:] +    # i, j+1
        V_local[1:-1, :-2]     # i, j-1
    )

    # Restore boundary values (don't update where mask is True)
    V_new[mask_local] = V_local[mask_local]

    return V_new


def check_convergence_global(V_new, V_old, tolerance, comm):
    """
    Check global convergence by finding maximum difference across all processes.

    Parameters:
    -----------
    V_new : ndarray
        New local subdomain
    V_old : ndarray
        Old local subdomain
    tolerance : float
        Convergence threshold
    comm : MPI.Comm
        MPI communicator

    Returns:
    --------
    converged : bool
        True if globally converged
    global_max_diff : float
        Maximum difference across all processes
    """
    # Calculate local maximum difference (excluding halo)
    local_diff = np.max(np.abs(V_new[1:-1, 1:-1] - V_old[1:-1, 1:-1]))

    # Find global maximum across all processes
    global_max_diff = comm.allreduce(local_diff, op=MPI.MAX)

    converged = global_max_diff < tolerance

    return converged, global_max_diff


def gather_global_solution(V_local, N, dims, coords, local_shape, global_start, comm_cart):
    """
    Gather local subdomains to reconstruct global solution on rank 0.

    Parameters:
    -----------
    V_local : ndarray
        Local subdomain with halo
    N : int
        Global grid size
    dims : list
        Process grid dimensions
    coords : tuple
        This process coordinates
    local_shape : tuple
        Local shape without halo
    global_start : tuple
        Starting indices in global grid
    comm_cart : MPI.Cartcomm
        Cartesian communicator

    Returns:
    --------
    V_global : ndarray or None
        Global solution (only on rank 0)
    """
    local_rows, local_cols = local_shape
    row_start, col_start = global_start

    # Extract interior (no halo) from local array
    V_interior = V_local[1:-1, 1:-1].copy()

    # Gather all subdomains to rank 0
    all_subdomains = comm.gather(V_interior, root=0)

    if rank == 0:
        # Reconstruct global grid
        V_global = np.zeros((N, N), dtype=np.float64)

        for p in range(size):
            p_coords = comm_cart.Get_coords(p)
            p_local_shape, p_global_start = decompose_domain(N, dims, p_coords)
            p_rows, p_cols = p_local_shape
            p_row_start, p_col_start = p_global_start

            V_global[p_row_start:p_row_start+p_rows,
                    p_col_start:p_col_start+p_cols] = all_subdomains[p]

        return V_global
    else:
        return None


def solve_laplace_mpi(N, V0=100.0, inner_ratio=0.3, tolerance=1e-6, max_iterations=200000):
    """
    Solve 2D Laplace equation using parallel MPI Jacobi method.

    Parameters:
    -----------
    N : int
        Global grid size (N x N)
    V0 : float
        Inner conductor potential
    inner_ratio : float
        Inner conductor size ratio
    tolerance : float
        Convergence threshold
    max_iterations : int
        Maximum iterations

    Returns:
    --------
    results : dict
        Dictionary with solution and timing information
    """
    # Create 2D Cartesian topology
    dims, comm_cart, coords = create_cartesian_topology(size)

    if rank == 0:
        print(f"MPI Parallel Laplace Solver")
        print(f"{'='*60}")
        print(f"Grid size: {N} x {N}")
        print(f"Number of processes: {size}")
        print(f"Process grid: {dims[0]} x {dims[1]}")
        print(f"Inner conductor potential: {V0}")
        print(f"Tolerance: {tolerance}")
        print(f"{'='*60}")

        # Initialize global grid
        V_global, mask_global = initialize_grid(N, V0, inner_ratio)
    else:
        V_global = None
        mask_global = None

    # Distribute grid to all processes
    V_local, mask_local, local_shape, global_start = distribute_grid(
        V_global, mask_global, N, dims, coords, comm_cart
    )

    # Synchronize before starting timer
    comm.Barrier()

    # Start timing (only rank 0 records, but all must sync)
    if rank == 0:
        start_time = MPI.Wtime()

    # Iterative solver
    iteration = 0
    converged = False

    while iteration < max_iterations:
        # Exchange halo layers
        exchange_halo(V_local, comm_cart, dims, coords)

        # Perform local Jacobi iteration
        V_new = jacobi_iteration_local(V_local, mask_local)

        # Check global convergence
        converged, global_max_diff = check_convergence_global(V_new, V_local, tolerance, comm)

        # Update for next iteration
        V_local = V_new
        iteration += 1

        # Print progress (rank 0 only)
        if rank == 0 and iteration % 500 == 0:
            print(f"Iteration {iteration:6d}: max_diff = {global_max_diff:.6e}")

        if converged:
            break

    # Synchronize before stopping timer
    comm.Barrier()

    # End timing
    if rank == 0:
        end_time = MPI.Wtime()
        elapsed_time = end_time - start_time
    else:
        elapsed_time = 0

    # Gather global solution
    V_final = gather_global_solution(V_local, N, dims, coords, local_shape, global_start, comm_cart)

    if rank == 0:
        print(f"{'='*60}")
        if converged:
            print(f"✓ Converged in {iteration} iterations")
        else:
            print(f"✗ Did not converge after {iteration} iterations")
        print(f"Computation time: {elapsed_time:.4f} seconds")
        print(f"Time per iteration: {elapsed_time/iteration*1000:.4f} ms")
        print(f"{'='*60}")

    return {
        'V': V_final,
        'iterations': iteration,
        'time': elapsed_time,
        'converged': converged,
        'N': N,
        'processes': size
    }


def main():
    """Main entry point for MPI script."""
    # Parse command line arguments
    if len(sys.argv) < 2:
        if rank == 0:
            print("Usage: mpiexec -n <P> python 2_parallel_mpi_experiments.py <N> [output_file]")
            print("  N: grid size")
            print("  output_file: optional JSON output file")
        sys.exit(1)

    N = int(sys.argv[1])
    output_file = sys.argv[2] if len(sys.argv) > 2 else None

    # Solve
    result = solve_laplace_mpi(
        N=N,
        V0=100.0,
        inner_ratio=0.3,
        tolerance=1e-6,
        max_iterations=200000
    )

    # Save results (rank 0 only)
    if rank == 0:
        # Save solution array
        output_dir = Path("results")
        output_dir.mkdir(exist_ok=True)

        np.save(output_dir / f"parallel_solution_N{N}_P{size}.npy", result['V'])

        # Save timing data
        if output_file:
            timing_data = {
                'method': 'jacobi_mpi',
                'N': int(N),  # Ensure it's Python int
                'processes': int(size),  # Ensure it's Python int
                'iterations': int(result['iterations']),  # Convert from numpy
                'time': float(result['time']),  # Convert from numpy
                'converged': bool(result['converged'])  # Convert np.bool_ to bool
            }

            with open(output_file, 'w') as f:
                json.dump(timing_data, f, indent=2)

            print(f"\nResults saved to {output_file}")


if __name__ == "__main__":
    main()
