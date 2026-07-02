# Model Weights

GitHub rejects regular Git files larger than 100 MB. The trained checkpoint in this project is about 240 MB, so it is intentionally excluded from the repository.

## Expected Local Layout

```text
checkpoints/asr/
├── best_model.pt          # not tracked
├── tokenizer.json         # tracked
├── train_summary.json     # tracked
└── training_history.json  # tracked
```

## Running Without Weights

Without `best_model.pt`, you can still inspect code, generate manifests, train a new model, and read experiment metadata. Inference and the Web demo require a checkpoint.

## Override Paths

The default Flask app paths can be changed with environment variables:

```bash
ASR_CHECKPOINT=/path/to/best_model.pt
ASR_TOKENIZER=/path/to/tokenizer.json
python app.py
```

## Recommended Publication Option

For a public portfolio repository, keep source code in Git and publish large model weights separately as:

- GitHub Release assets,
- a cloud storage link,
- or an internal artifact registry.

This keeps the repository cloneable while still allowing the trained model to be distributed when needed.
