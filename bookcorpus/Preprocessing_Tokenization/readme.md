# WikiText-2 Preprocessing & Tokenization

This project contains the preprocessing and tokenization pipeline for the WikiText-2 dataset, prepared for BERT-based language modeling tasks.

## Contents
- `preprocessing.ipynb` — Notebook with preprocessing and tokenization steps  
- `training.ipynb` — Notebook that loads the tokenized data  
- `wikitext2/` — Raw WikiText-2 parquet files  
- `wikitext2/tokenized/` — Tokenized train/validation/test parquet files  

## Preprocessing
- Removed leading and trailing whitespace  
- Filtered out empty text entries  

## Tokenization
- Tokenizer: **bert-base-uncased**  
- Maximum sequence length: **512**  
- Fixed-length padding  
- Truncation enabled  

Each tokenized record includes:
- `input_ids`  
- `attention_mask`  
- `token_type_ids`  

## Why Parquet Instead of Raw Text Files?
Parquet provides:
- Faster loading and processing  
- Smaller, compressed file size  
- A clean, column-based structure  
- Reduced formatting and encoding issues  
- Better compatibility with the HuggingFace Datasets library  

## Output Files
Tokenized dataset files are located in `wikitext2/tokenized/`:
- `train_tokenized.parquet`  
- `validation_tokenized.parquet`  
- `test_tokenized.parquet`  