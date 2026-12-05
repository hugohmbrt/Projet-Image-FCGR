#!/usr/bin/env bash
# Télécharge un génome complet de référence par espèce pour chaque genre (outil NCBI `datasets`).
# Bacillus est désigné par son taxid (1386), le nom étant aussi celui d'un genre d'insectes.
set -e
mkdir -p genomes
cd genomes

download() {
    datasets download genome taxon "$1" --reference --assembly-level complete --dehydrated --filename "$2.zip"
    unzip -o -q "$2.zip" -d "$2"
    datasets rehydrate --directory "$2"
}

download 1386 bacillus
download "Streptococcus" streptococcus
download "Staphylococcus" staphylococcus
