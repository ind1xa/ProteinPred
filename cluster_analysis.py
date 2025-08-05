import csv
from collections import defaultdict, Counter

emapper_files = ["/beegfs/group/NR-2025-03-003/Project/Data/emapper_Borr_Mollicutes_annot.txt.emapper.annotations", 
                 "/beegfs/group/NR-2025-03-003/Project/emapper_Lactob_annot.txt.emapper.annotations", 
                 "/beegfs/group/NR-2025-03-003/Project/Data/emapper_Myxo_annot.txt.emapper.annotations",
                 "/beegfs/group/NR-2025-03-003/Project/Data/db_annotated.emapper.annotations",
                 "/beegfs/group/NR-2025-03-003/Project/emapper_todo_annot_low_tresh.txt.emapper.annotations", 
                 "/beegfs/group/NR-2025-03-003/Project/emapper_todo_annot.txt.emapper.annotations",
                 "/beegfs/group/NR-2025-03-003/Project/emapper_todo_annot_lower_tresh.txt.emapper.annotations"]

cog_map = {}
for filename in emapper_files:
    with open(filename) as anno_file:
        filtered_lines = (line for line in anno_file if not line.startswith("##"))
        reader = csv.DictReader(filtered_lines, delimiter="\t")
        for row in reader:
            query_id = row["#query"]
            query_id_clean = query_id.split("\\")[0]
            cog = row["COG_category"] or "-"
            if query_id_clean not in cog_map:
                cog_map[query_id_clean] = cog
            elif cog_map[query_id_clean] == "-" and cog != "-":
                cog_map[query_id_clean] = cog
            elif cog_map[query_id_clean] == "S" and cog != "S" and cog != "-":
                cog_map[query_id_clean] = cog
print("Progress: emapper files loaded.")

clusters = defaultdict(list)
with open("/beegfs/group/NR-2025-03-003/Project/Clustering_all/results_0_8/db_clu_all.tsv") as cluster_file:
    for line in cluster_file:
        rep, member = line.strip().split("\t")
        clusters[rep].append(member)
print("Progress: clusters loaded.")

# todo_entries = []

with open("/beegfs/group/NR-2025-03-003/Project/cluster_analysis_with_euk_3.txt", "w") as out_file:
    for rep, members in clusters.items():
        all_members = set(members)
        all_members.add(rep)
        cluster_size = len(all_members)

        cog_counter = Counter()
        for m in all_members:
            cog_string = cog_map.get(m, "-")
            if cog_string in ("TODO", "-"):
                continue
            for cog_letter in cog_string:
                cog_counter[cog_letter] += 1

        cog_set = {cog for cog, count in cog_counter.items() if count / cluster_size >= 0.85}

        ## special case
        all_cogs_in_cluster = set()
        all_member_cogs = []
        for m in all_members:
            cog_string = cog_map.get(m, "TODO")
            if cog_string not in ("TODO", "-"):
                all_member_cogs.append(cog_string)
                for cog_letter in cog_string:
                    all_cogs_in_cluster.add(cog_letter)

        non_trivial_cogs = all_cogs_in_cluster - {"S"}

        if len(non_trivial_cogs) == 1:
            cog_set = non_trivial_cogs
        else:
            not_ok = False
            for letter in all_cogs_in_cluster:
                for m in all_member_cogs:
                    if m == "S":
                        continue
                    if letter not in m:
                        not_ok = True
                        break
            if not not_ok:
                cog_set = non_trivial_cogs
    
        ##

        if not cog_set:
            cog_set.add("-")

        cog_print = ",".join(sorted(cog_set))

        out_file.write(f"{rep}\t{cluster_size}\n")
        out_file.write(cog_print)
        out_file.write(f"\n--\n")

        for m in all_members:
            out_file.write(f"{m}\t{cog_map.get(m, 'TODO')}\n")
            # if cog_map.get(m, "TODO") == "TODO":
            #     todo_entries.append(m)

        out_file.write(f"\n\n")

# print("\nElements with 'TODO':")
# for entry in todo_entries:
#     print(entry)
