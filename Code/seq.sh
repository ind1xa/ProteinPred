#PBS -q gpu
#PBS -l select=1:ncpus=2:mem=32gb:ngpus=4
#PBS -N run-bio_embeddings
#PBS -j oe
#PBS -o bio_embeddings.log

cd /lustre/group/NR-2025-03-003/Project

module load scientific/bio_embeddings/v0.2.3

bio_embeddings-run Code/seq2vec.py