"""Reconstruit le dossier data/ à partir des génomes téléchargés par download_genomes.sh.

Les fichiers de data/ sont déjà fournis : ce script n'est utile que pour tout refaire depuis NCBI.
Le calcul des FCGR des génomes entiers prend plusieurs minutes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcgr import compute_fcgr, read_chromosome

SEED = 0
K_GENOME = 7
FRAGMENT_LENGTH = 1000
K_FRAGMENT = 4
FRAGMENTS_PER_TRAIN_GENOME = 200
FRAGMENTS_PER_TEST_GENOME = 50

GENERA_DIRS = {"Bacillus": "bacillus", "Streptococcus": "streptococcus", "Staphylococcus": "staphylococcus"}
GENOMES_DIR = Path("genomes")
DATA_DIR = Path("data")


def list_genomes():
    rows = []
    for genus, folder in GENERA_DIRS.items():
        ncbi_dir = GENOMES_DIR / folder / "ncbi_dataset" / "data"
        organisms = {}
        with open(ncbi_dir / "assembly_data_report.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                organisms[rec["accession"]] = rec["organism"]["organismName"]
        for genome_dir in sorted(ncbi_dir.iterdir()):
            fasta_files = list(genome_dir.glob("*.fna")) if genome_dir.is_dir() else []
            if fasta_files:
                rows.append({"accession": genome_dir.name, "genus": genus,
                             "organism": organisms.get(genome_dir.name, genome_dir.name),
                             "fasta": str(fasta_files[0])})
    return pd.DataFrame(rows)


def balance_and_split(genomes):
    # Autant de génomes par genre que dans le plus petit, puis 20 % des espèces en test.
    n_min = genomes["genus"].value_counts().min()
    genomes = pd.concat([group.sample(n=n_min, random_state=SEED)
                         for _, group in genomes.groupby("genus")]).reset_index(drop=True)
    genomes["species"] = genomes["organism"].str.split().str[:2].str.join(" ")
    species = genomes["species"].unique()
    np.random.default_rng(SEED).shuffle(species)
    test_species = set(species[:int(0.2 * len(species))])
    genomes["split"] = np.where(genomes["species"].isin(test_species), "test", "train")
    return genomes


def main():
    DATA_DIR.mkdir(exist_ok=True)
    genomes = balance_and_split(list_genomes())
    genomes[["accession", "genus", "species", "organism", "split"]].to_csv(DATA_DIR / "genomes.csv", index=False)

    rng = np.random.default_rng(SEED)
    genome_counts, fragment_counts, genome_index, starts = [], [], [], []
    for i, row in genomes.iterrows():
        chromosome = read_chromosome(row["fasta"])
        genome_counts.append(compute_fcgr(chromosome, K_GENOME))
        n = FRAGMENTS_PER_TEST_GENOME if row["split"] == "test" else FRAGMENTS_PER_TRAIN_GENOME
        for start in rng.integers(0, len(chromosome) - FRAGMENT_LENGTH, size=n):
            fragment_counts.append(compute_fcgr(chromosome[start:start + FRAGMENT_LENGTH], K_FRAGMENT))
            genome_index.append(i)
            starts.append(start)
        print(f"{i + 1:3d}/{len(genomes)}  {row['organism']}")

    np.savez_compressed(DATA_DIR / f"fcgr_genomes_k{K_GENOME}.npz",
                        counts=np.array(genome_counts, dtype=np.uint16))
    np.savez_compressed(DATA_DIR / f"fcgr_fragments_L{FRAGMENT_LENGTH}_k{K_FRAGMENT}.npz",
                        counts=np.array(fragment_counts, dtype=np.uint16),
                        genome_index=np.array(genome_index, dtype=np.int16),
                        start=np.array(starts, dtype=np.int64))


if __name__ == "__main__":
    main()
