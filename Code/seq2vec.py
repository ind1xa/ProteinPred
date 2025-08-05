import pickle
from pathlib import Path
from bio_embeddings.embed import SeqVecEmbedder
import glob
import sys


embedder = SeqVecEmbedder()


seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/DB_all_2025") 


def read_fasta(fasta_path):
    sequences = {}
    with open(fasta_path, 'r') as f:
        identifier = None
        seq = []
        for line in f:
            if line.startswith(">"):
                if identifier:
                    sequences[identifier] = "".join(seq)
                identifier = line.strip().split()[0][1:]  
                seq = []
            else:
                seq.append(line.strip().upper())
        if identifier:
            sequences[identifier] = "".join(seq)  
    return sequences

done_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/all_2025_Emb")
already_done = []
for fasta_file in done_dir.glob("*.pkl"):
    already_done.append(fasta_file.name[:-4])
print(already_done)

# first_number = sys.argv[1]
# second_number = sys.argv[2]
# third_number = sys.argv[3]

for fasta_file in seq_dir.glob("*.faa"):  
    if (fasta_file.name[:-4] in already_done): # or (fasta_file.name[0] != first_number)): #and fasta_file.name[0:2] != second_number and fasta_file.name[0:2] != third_number)
        print("skipping " + fasta_file.name[:-4])
        continue
    else:
        print("working on " + fasta_file.name[:-4])
    sequences = read_fasta(fasta_file)
    embeddings = {}
    for identifier, sequence in sequences.items():
        embedding = embedder.embed(sequence)  # returns (3, L, 1024)
        embeddings[identifier] = embedding.sum(axis=0)  # sum over layers (L, 1024)

   
    with open(f"/lustre/group/NR-2025-03-003/Project/Data/all_2025_Emb/{fasta_file.name[:-4]}.pkl", "wb") as f:
        pickle.dump(embeddings, f)

    print(f"Saved {len(embeddings)} embeddings from {fasta_file}")
