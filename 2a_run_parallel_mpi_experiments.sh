#!/bin/bash
#SBATCH --job-name=laplace_mpi
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=24
#SBATCH --time=02:00:00
#SBATCH --account=plgar2025-cpu
#SBATCH --qos=normal
#SBATCH --partition=plgrid
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Load required modules
module load python/3.11
module load openmpi/4.1
module load scipy-bundle/2021.10-intel-2021b

# Ensure output directories exist
mkdir -p results
mkdir -p logs

# Grid sizes to test
GRIDS="128 256 512 1024"

# Process counts to test
PROCS="1 2 4 8 16 24 32 48"

echo "Starting parallel experiments..."
echo "Grid sizes: $GRIDS"
echo "Process counts: $PROCS"
echo "======================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node list: $SLURM_JOB_NODELIST"
echo "Start time: $(date)"
echo "======================================"

# Run experiments
for N in $GRIDS; do
    for P in $PROCS; do
        echo ""
        echo "Running N=$N, P=$P..."
        OUTPUT_FILE="results/parallel_N${N}_P${P}.json"
        mpiexec -n $P python 2_parallel_mpi_experiments.py "$N" "$OUTPUT_FILE"
        if [ $? -eq 0 ]; then
            echo "  ✓ Success ($OUTPUT_FILE)"
        else
            echo "  ✗ Failed ($OUTPUT_FILE)"
        fi
    done
done

echo ""
echo "======================================"
echo "All experiments completed!"
echo "End time: $(date)"
echo "Results saved in results/"
