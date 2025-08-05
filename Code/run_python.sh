#PBS -N analyse
#PBS -q cpu
#PBS -l select=1:ncpus=16:mem=50gb
#PBS -j oe
#PBS -o S_to_S_noeuk.log
#PBS -l walltime=10:00:00

apptainer exec ubuntu_20.04.sif /usr/bin/python3 /lustre/group/NR-2025-03-003/Project/Code/analyse.py
