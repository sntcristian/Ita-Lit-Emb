# Italian Literary Embeddings

This is the repository of the paper **"Analysing Genre Evolution in 600 Years of Italian Literature with Distributional Semantics"**. This repository contains a series of scripts to carry a comparative analysis of text embeddings methods for capturing genre information using a large collection of Italian books.

<p align="center">
  <img src="extra/dante_banner.png" alt="Dante Alighieri e l'Intelligenza Artificiale" width="100%">
</p>

## Install Requirements


```
conda create -n italitemb -y python=3.11 && conda activate italitemb
pip install -r requirements.txt
```

## Download Bibit Corpus and Sample Book Chunks

To reproduce the data pre-processing scripts used to generate the datasets in our paper, you can execute the following Shell script:

```
chmod +x download_data.sh
./download_data.sh
```

On Windows, you can download and process the corpus by executing `bibit_scraper.py`, `process_xmls.py`, `sample_global.py` and `sample_diachronic.py` sequentially. 


## Perform classification experiments

To train a MLP head on either sparse or dense text representations for genre or century classification, you can run:

```
python train_mlp.py \
    --csv data/global/chunks_by_genre.csv \
    --encoder st \
    --model Qwen/Qwen3-Embedding-8B \
    --hidden-dim 4096 \
    --out-dir results/global/qwen3
```

## Perform Diachronic Genre Structure Analysis

To use the diachronic genre dataset to perform a geometric analysis of the embedding space for chunks in each genre, you can run: 

```
python genre_structure.py \
    --input-dir data/diachronic \
    --output-dir results/diachronic/qwen3 \
    --encoder st \
    --model Qwen/Qwen3-Embedding-8B \
    --ks 5 10 \
```

## Disclaimer

The data used in this research project comes from the collection of [Biblioteca Italiana](http://www.bibliotecaitaliana.it/), that is publicly available for research and study purposes. This repository distributes only the code to download part of the collection, sample the datasets, and run the experiments; it does not redistribute any full texts. The texts remain © Biblioteca Italiana and are subject to their terms of use (free download, attribution required, non-commercial use); users who obtain the corpus via these scripts are responsible for complying with those terms.