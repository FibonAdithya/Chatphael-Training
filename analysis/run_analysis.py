"""
Run all three interpretability analyses on a trained LoRA checkpoint.

Usage (after training):
    python -m analysis.run_analysis \
        --adapter  friend_quotes_model_qwen/lora_adapter \
        --quotes   quotes.txt \
        --out      analysis/figures

Outputs (saved to --out/):
    lora_norms.png        LoRA delta Frobenius norms per layer
    logit_lens_base.png   Logit lens on base model
    logit_lens_ft.png     Logit lens on fine-tuned model
    cka_matrix.png        Full NxN CKA heatmap
    cka_diagonal.png      Per-layer CKA line plot
"""
import argparse
import torch
from pathlib import Path

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def _load_base_model(device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    return model, tok


def _load_ft_model(adapter_path: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        device_map=device,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model, tok


def _sample_quotes(quotes_file: str, n: int = 20) -> list[str]:
    import random
    with open(quotes_file) as f:
        quotes = [l.strip() for l in f if l.strip()]
    random.seed(42)
    return random.sample(quotes, min(n, len(quotes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="Path to saved LoRA adapter directory")
    parser.add_argument("--quotes", default="quotes.txt")
    parser.add_argument("--out", default="analysis/figures")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--logit-lens-quote", default=None,
                        help="Specific quote to run logit lens on (default: first sampled quote)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from analysis.lora_delta import load_and_extract
    from analysis.logit_lens import LogitLensAnalyzer, collect_hidden_states
    from analysis.cka import compute_layer_cka_matrix_from_states
    from analysis import visualize

    print("Loading models...")
    base_model, base_tok = _load_base_model(args.device)
    ft_model, ft_tok = _load_ft_model(args.adapter, args.device)

    quotes = _sample_quotes(args.quotes)
    lens_quote = args.logit_lens_quote or quotes[0]

    # --- 1. LoRA delta norms ---
    print("Computing LoRA delta norms...")
    norms = load_and_extract(args.adapter)
    fig = visualize.plot_adapter_norms(norms, save_path=str(out_dir / "lora_norms.png"))
    print(f"  Saved {out_dir / 'lora_norms.png'}")

    # --- 2. Logit lens ---
    print(f"Running logit lens on: '{lens_quote[:60]}...'")
    base_analyzer = LogitLensAnalyzer(base_model, base_tok, layers_attr="model.layers")
    ft_analyzer = LogitLensAnalyzer(ft_model, ft_tok, layers_attr="model.layers")

    base_lens = base_analyzer.run(lens_quote)
    ft_lens = ft_analyzer.run(lens_quote)

    visualize.plot_logit_lens(
        base_lens, base_tok,
        title=f"Logit Lens — Base Model",
        save_path=str(out_dir / "logit_lens_base.png"),
    )
    visualize.plot_logit_lens(
        ft_lens, ft_tok,
        title=f"Logit Lens — Fine-tuned Model",
        save_path=str(out_dir / "logit_lens_ft.png"),
    )
    print(f"  Saved logit_lens_{{base,ft}}.png")

    # --- 3. CKA ---
    print("Computing CKA matrix (this may take a few minutes on CPU)...")
    base_states = collect_hidden_states(base_model, base_tok, quotes, layers_attr="model.layers")
    ft_states   = collect_hidden_states(ft_model, ft_tok, quotes, layers_attr="model.layers")

    cka_mat = compute_layer_cka_matrix_from_states(base_states, ft_states)

    visualize.plot_cka_matrix(cka_mat, save_path=str(out_dir / "cka_matrix.png"))
    visualize.plot_cka_diagonal(cka_mat, save_path=str(out_dir / "cka_diagonal.png"))
    print(f"  Saved cka_matrix.png and cka_diagonal.png")

    print(f"\nAll figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
