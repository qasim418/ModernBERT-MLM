# ModernBERT Masked Language Modeling Project

A from-scratch PyTorch implementation of a modern BERT-style masked language model trained on tokenized WikiText-2 and BookCorpus data.

This repository contains the model architecture, training pipelines, tokenizer assets, evaluation utilities, notebooks, and final visualization artifacts used to study a compact ModernBERT encoder for masked token prediction.

## Highlights

- Custom BERT encoder implemented in PyTorch
- Masked language modeling objective with dynamic 15% token masking
- Rotary positional embeddings instead of learned absolute position embeddings
- RMSNorm pre-normalization blocks
- SwiGLU feed-forward layers
- PyTorch scaled dot-product attention
- Mixed precision training with AMP
- Single-machine `DataParallel` and distributed `DDP` training scripts
- Training logs, checkpoints, evaluation helper, and report-ready figures

## Project Snapshot

| Area | What is included |
| --- | --- |
| Model | `BERTConfig`, `BERTModel`, `EncoderBlock`, `BERTForMaskedLM` |
| Training | `pipeline.py` for standard training, `pipeline_ddp.py` for multi-GPU DDP |
| Data | Tokenized WikiText-2 and BookCorpus parquet files |
| Tokenizer | Local BERT tokenizer files under `tokenizer/` |
| Evaluation | `test_model.py` for masked token prediction examples |
| Visualization | Training dashboards and final report figures under `results/final_visualizations/` |
| Documentation | Full technical notes in `DOCUMENTATION.md` |

## Architecture

The model follows the BERT masked language modeling pattern, but uses several modern transformer choices:

```text
input_ids
  -> token embeddings
  -> repeated encoder blocks
       -> RMSNorm
       -> multi-head bidirectional self-attention
       -> optional RoPE on query/key tensors
       -> residual connection
       -> RMSNorm
       -> SwiGLU feed-forward network
       -> residual connection
  -> final RMSNorm
  -> MLM linear head
  -> vocabulary logits
```

The main training configuration in the pipelines builds a compact model with:

| Setting | Value |
| --- | --- |
| Hidden size | 384 |
| Layers | 12 |
| Attention heads | 6 |
| Max sequence length | 512 |
| Dropout | 0.1 |
| Objective | Masked language modeling |
| Optimizer | AdamW |
| Scheduler | OneCycleLR |

The larger evaluation config in `test_model.py` loads the `BERT-L` checkpoint path from `config.yaml`.

## Repository Structure

```text
.
|-- model.py                       # BERT config, encoder, and MLM model
|-- rope.py                        # Rotary positional embedding utilities
|-- swiglu.py                      # SwiGLU feed-forward module
|-- pipeline.py                    # Single-process / DataParallel training
|-- pipeline_ddp.py                # DistributedDataParallel training
|-- test_model.py                  # Masked token prediction demo
|-- visualize_training.py          # Basic training plots
|-- visualize_results.py           # Publication-style plots and metrics table
|-- config.yaml                    # Named checkpoint paths
|-- tokenizer/                     # Local tokenizer assets
|-- wikitext2/                     # Raw and tokenized WikiText-2 parquet data
|-- bookcorpus/                    # Tokenized BookCorpus subset and preprocessing notes
|-- results/final_visualizations/  # Final figures used for analysis/reporting
`-- DOCUMENTATION.md               # Detailed project documentation
```

## Setup

Create and activate a Python environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU training, install a PyTorch build that matches your CUDA version from the official PyTorch instructions.

## Data

The training scripts expect local parquet files at these paths:

```text
wikitext2/tokenized/train_tokenized.parquet
wikitext2/tokenized/validation_tokenized.parquet
wikitext2/tokenized/test_tokenized.parquet
bookcorpus/tokenized/train_tokenized_subset.parquet
```

Each tokenized record is expected to include BERT-style fields such as:

- `input_ids`
- `attention_mask`
- `token_type_ids`

The dynamic MLM labels are created at batch time by HuggingFace's `DataCollatorForLanguageModeling`.

## Training

Run standard training:

```bash
python pipeline.py
```

Run distributed multi-GPU training:

```bash
torchrun --nproc_per_node=4 pipeline_ddp.py
```

The training loop saves:

- `best_modernbert.pth` when validation accuracy improves
- `modernbert_final.pth` after training completes
- `training_log.json` with epoch-level metrics
- `training_checkpoint.pth` when using the DDP pipeline

## Evaluation

Update `config.yaml` so the desired model name points to an available checkpoint, then run:

```bash
python test_model.py
```

The script loads a checkpoint, inserts predictions for `[MASK]` tokens, and prints sample completions.

## Visualization

Generate training plots from `training_log.json`:

```bash
python visualize_training.py
```

Generate report-ready plots and a metrics table:

```bash
python visualize_results.py
```

Final visualizations are already collected in:

```text
results/final_visualizations/
```

Examples include validation accuracy comparisons, reproducibility analysis, parameter efficiency, training dynamics, convergence analysis, and a final radar chart.

## Key Files

| File | Purpose |
| --- | --- |
| `model.py` | Defines the configurable ModernBERT encoder and MLM head |
| `rope.py` | Precomputes and applies rotary position embeddings |
| `swiglu.py` | Implements the gated feed-forward block |
| `pipeline.py` | Trains with local parquet datasets and optional `DataParallel` |
| `pipeline_ddp.py` | Trains with `DistributedDataParallel`, distributed samplers, checkpoint resume, and metric aggregation |
| `test_model.py` | Loads trained weights and performs masked-token inference |
| `visualize_results.py` | Builds loss, accuracy, learning-rate, dashboard, and generalization-gap figures |

## Notes

- The current scripts are research/training scripts, not a packaged Python library.
- Checkpoint files are intentionally ignored by Git because they can be large.
- Some generated console text in older scripts contains encoding artifacts; the modeling and training logic is unaffected.
- `requirements.txt` lists the minimal Python packages, but CUDA-specific PyTorch installation may require a platform-specific command.

## Authors and Academic Context

Developed by:

- Muhammad Qasim
- Aiman Ahmed
- Farhan Mohammed

This project was completed as part of the Machine Learning course at Wichita State University in Fall 2025 under Dr. Shruti Krishnagar.

## License

This project is released under the MIT License. See `LICENSE` for details.
