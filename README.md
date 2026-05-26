# ChatPhael

LoRA fine-tuning of [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) on casual friend quotes, with interpretability analyses to understand what the model learned.

## Quick Start

```bash
git clone https://github.com/FibonAdithya/ChatPhael.git
cd ChatPhael
pip install -r requirements.txt

# Add your quotes (one per line) to quotes.txt, then train:
python model_training.py

# Run interpretability analyses:
python -m analysis.run_analysis --model-path friend_quotes_model
```

Or use the Colab notebook for an end-to-end run: [`analysis/interpretability_colab.ipynb`](analysis/interpretability_colab.ipynb)

## Interpretability Analyses

Three analyses are run after training:

| Analysis | What it measures |
|---|---|
| **LoRA Delta** | Weight changes introduced by fine-tuning — which layers were most affected |
| **Logit Lens** | How token predictions evolve layer-by-layer through the model |
| **CKA (Centered Kernel Alignment)** | Representational similarity between base and fine-tuned model layers |

Results are saved as PNG figures in `figures/`.

## Using the Colab Notebook

[`analysis/interpretability_colab.ipynb`](analysis/interpretability_colab.ipynb) walks through:
1. Installing dependencies
2. Training the LoRA adapter
3. Running all three analyses
4. Displaying the output figures inline

## Expected Outputs

After training and analysis:
```
friend_quotes_model/   ← fine-tuned adapter weights (gitignored)
figures/
├── lora_delta.png
├── logit_lens.png
└── cka_similarity.png
```

## Running Tests

```bash
pytest tests/
```
