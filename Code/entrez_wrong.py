from Bio import Entrez
import os
import gzip
import shutil

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

Entrez.email = "ib53053@fer.hr"

mapping_file = open("/lustre/group/NR-2025-03-003/Project/Data/taxIDs_Lactobacillales_new.txt", "w")
mapping_file.write(f"taxID\tSpecies_name\tFile_name\tAccession_code\tSource\tGroup\n")

with open("/lustre/group/NR-2025-03-003/Project/Data/taxIDs_Lactobacillales.txt") as f:
    #skip first n lines
    n = 1
    for _ in range(n):
        f.readline()
    for line in f:
        taxid = line.split("\t")[0]
        handle = Entrez.esearch(db="protein", term=f"txid{taxid}[Organism:exp]", retmax=0)
        record = Entrez.read(handle)
        count = int(record["Count"])

        if count > 0:
            handle = Entrez.esearch(db="protein", term=f"txid{taxid}[Organism:exp]", retmax=count)
            record = Entrez.read(handle)
            id_list = record["IdList"]
        handle.close()

        try:
            handle = Entrez.efetch(db="taxonomy", id=taxid, retmode="xml")
            records = Entrez.read(handle)
            taxon_name = records[0]["ScientificName"]
            handle.close()
        except:
            taxon_name = "ERROR"
        
        species_name = taxon_name.replace(" ", "_")
        species_name = species_name.replace("/", "_")

        ids = ",".join(id_list)
        handle = Entrez.efetch(db="protein", id=ids, rettype="fasta", retmode="text")
        fasta_data = handle.read()
        # print(fasta_data)
        handle.close()

        lineage = records[0]['LineageEx']
        group = "NA"
        for entry in lineage:
            if entry['Rank'] == 'family':
                group = entry['ScientificName']
                break

        source = "NCBI"

        filename = f"{species_name}.faa"

        fasta_filename = f"/lustre/group/NR-2025-03-003/Project/Data/DB_Lactob_original/{filename}"

        handle = Entrez.esearch(db="assembly", term=f"txid{taxid}[Organism:exp]", retmax=1)
        record = Entrez.read(handle)
        id_list = record["IdList"]
        if id_list:
            assembly_id = id_list[0]
            handle = Entrez.esummary(db="assembly", id=assembly_id, retmode="xml")
            summary = Entrez.read(handle)
            accession_code = summary['DocumentSummarySet']['DocumentSummary'][0]['AssemblyAccession']
        else:
            accession_code = "NA"

        with open(fasta_filename, "w") as fasta_file:
            if (fasta_data == "Supplied+id+parameter+is+empty.\n"):
                fasta_file.write("ERROR")
                continue
            
            fasta_file.write(fasta_data)

        mapping_file.write(f"{taxid}\t{species_name}\t{filename}\t{accession_code}\t{source}\t{group}\n")

mapping_file.close()
print("Done.")