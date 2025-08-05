#PBS -N train_4mer_noeuk
#PBS -q gpu
#PBS -l select=1:ncpus=16:mem=50gb:ngpus=1
#PBS -j oe
#PBS -l walltime=160:00:00
#PBS -o results_4mer_noeuk2.log

module load scientific/pytorch/1.14.0-ngc

# pomakni se u direktorij gdje se nalazi skripta
cd ${PBS_O_WORKDIR:-""}

export PYTHONNOUSERSITE=1

# potjeraj skriptu korištenjem run-singlegpu.sh
torchrun-singlenode.sh /lustre/group/NR-2025-03-003/Project/Code/model2_all.py

# apptainer exec ubuntu_20.04.sif /usr/bin/python3 /lustre/group/NR-2025-03-003/Project/Code/model2_all.py
