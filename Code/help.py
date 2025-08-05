import pickle
# from pathlib import Path
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
from sklearn.preprocessing import MultiLabelBinarizer

import os

# import tensorflow as tf
# print(tf.__version__)
# print(tf.config.list_physical_devices('GPU'))

# file_path = "/lustre/group/NR-2025-03-003/Project/Data/DB_Borr/224326.faa"

# count = 0
# with open(file_path, 'r') as f:
#     for line in f:
#         if line.startswith(">"):
#             count += 1

# print(count)


# dir1 = "/lustre/group/NR-2025-03-003/Project/Data/Borr_Emb"
# dir2 = "/lustre/group/NR-2025-03-003/Project/Data/all_2025_Emb"

# # List .pkl files in each directory
# files1 = set(f[:-4] for f in os.listdir(dir1) if f.endswith(".pkl"))
# files2 = set(f[:-4] for f in os.listdir(dir2) if f.endswith(".pkl"))

# # Find files in dir1 not in dir2
# only_in_dir1 = files2 - files1

# print("Files in map1 but not in map2:")
# for f in only_in_dir1:
#     print(f)

# numbers = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
# seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/DB_all_2025")  # Change this to your folder
# counter = 0
# for number in numbers:
#     counter = 0
#     for fasta_file in seq_dir.glob("*.faa"):  # Adjust file extension if needed
#         if (fasta_file.name[0:2] == str(number)):
#             counter += 1
#     print(str(number) + ":" + str(counter))


# dir = Path("/lustre/group/NR-2025-03-003/Project/MODEL2/train_paths.pkl")

with open("/lustre/group/NR-2025-03-003/Project/Encodings_Borr/mlb_all.pkl", "rb") as f:
    mlb = pickle.load(f)
print(mlb.classes_)
label = mlb.transform("K,L")
print(label)
# with open(dir, "rb") as f:
#     data = pickle.load(f)
#     for element in data:
#         with open(element, "rb") as f:
#             data2 = pickle.load(f)
#             print(data2["combined_cogs"])
#             print(mlb.inverse_transform(data2["combined_cogs"]))

# for fasta_file in dir.glob("*.pkl"):
#     print(fasta_file)
#     with open(fasta_file, "rb") as f:
#         data = pickle.load(f)
#     print(data)
#     break