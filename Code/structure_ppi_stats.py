import requests
from unipressed import IdMappingClient
import time
from pathlib import Path

def map_refseq_to_uniprot(refseq_ids):
    try:
        request = IdMappingClient.submit(
            source="RefSeq_Protein", dest="UniProtKB", ids=refseq_ids
        )
        time.sleep(10.0)
        return list(request.each_result())
    except:
        request = IdMappingClient.submit(
            source="RefSeq_Protein", dest="UniProtKB", ids=refseq_ids
        )
        time.sleep(30.0)
        return list(request.each_result())

def get_ids(filename):
    ids = []
    with open(filename, 'r') as f:
        seq = []
        for line in f:
            if line.startswith(">"):
                identifier = line.strip().split()[1]  # Extract ID from ">header"
                ids.append(identifier)
    return ids

def check_alphafold(uniprot_id):
    # url = f"https://alphafold.ebi.ac.uk/entry/{uniprot_id}"
    # r = requests.head(url)
    # return url if r.status_code == 200 else None
    return "has"

def search_json(obj, key, value):
    to_return = None
    if isinstance(obj, dict):
        for key2, value2 in obj.items():
            if isinstance(key2, str) and isinstance(value2, str):
                if key2 == key and value == value2:
                    to_return = "found"
                    break
            elif isinstance(value2, list):
                for item in value2:
                    if isinstance(item, dict):
                        to_return = search_json(item, key, value)
                        if to_return == "found":
                            break
                if to_return == "found":
                            break
            elif isinstance(value2, dict):
                to_return = search_json(value2, key, value)
                if to_return == "found":
                    break
    return to_return

def check_string(uniprot_id):
    # Fetch UniProt data in JSON format
    url = f"https://www.uniprot.org/uniprot/{uniprot_id}.json"
    response = requests.get(url)
    data = response.json()

    if search_json(data, "database", "STRING") is not None:
        return "exists"
    if search_json(data, "commentType", "SUBUNIT") is not None:
        return "maybe exists"
    return None

seq_dir = Path("/lustre/group/NR-2025-03-003/Project/Data/DB_Borr")
have_mapping = ("1417229.faa", "1155096.faa", "390236.faa", "498743.faa", "1417230.faa")
total_proteins = 0
total_mappings = 0
total_alphafold = 0
total_PPI = 0
for fasta_file in seq_dir.glob("*.faa"):
    ids = get_ids(fasta_file)
    print(str(fasta_file).split()[-1])
    print("NO of proteins: " + str(len(ids)))
    total_proteins += len(ids)
    if str(fasta_file).endswith(have_mapping):
        result = map_refseq_to_uniprot(ids)
        print("NO of mappings found: " + str(len(result)) + "  ->  " + str(len(result)/len(ids)) + "%")
        total_mappings += len(result)
        has_alphafold = 0
        has_PPI = 0
        for mapping in result:
            if check_alphafold(mapping["to"]) is not None:
                has_alphafold += 1
            if check_string(mapping["to"]) is not None:
                has_PPI += 1
        print("NO of structure available: " + str(has_alphafold) + "  ->  " + str(has_alphafold/len(ids)) + "%")
        print("NO of PPI available: " + str(has_PPI) + "  ->  " + str(has_PPI/len(ids)) + "%")
        total_alphafold += has_alphafold
        total_PPI += has_PPI
    print("----------------")

print()
print()
print("OVERALL STATS")
print("NO of proteins: " + str(total_proteins))
print("NO of mappings found: " + str(total_mappings) + "  ->  " + str(total_mappings/total_proteins) + "%")
print("NO of structure available: " + str(total_alphafold) + "  ->  " + str(total_alphafold/total_proteins) + "%")
print("NO of PPI available: " + str(total_PPI) + "  ->  " + str(total_PPI/total_proteins) + "%")

