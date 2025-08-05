#PBS -N train_lactob_no_sim_no_kmer
#PBS -q cpu
#PBS -l select=1:ncpus=16:mem=30gb
#PBS -j oe
#PBS -o results_lactob_no_sim_no_kmer.log
#PBS -l walltime=20:00:00

apptainer exec ubuntu_20.04.sif /usr/bin/python3 /lustre/group/NR-2025-03-003/Project/Code/model2_no_feat.py
