"""
LoRA fine-tuning of Qwen2.5-0.5B-Instruct on friend quotes.

Intended to run on Google Colab (free T4 GPU).
After training, merges LoRA weights into the base model and saves a
self-contained directory that can be copied to the Jetson Nano for inference
(no PEFT dependency required at inference time).

Usage (Colab):
    !pip install peft>=0.6.0 accelerate>=0.24.0 transformers>=4.35.0
    !python model_training.py --quotes quotes.txt --output ./friend_quotes_model_qwen
"""

import os
import random
import argparse
import torch
from pathlib import Path
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
)

# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def build_instruction_pairs(quotes: list[str]) -> list[dict]:
    """
    Expand 102 raw quotes into ~400 instruction–response pairs covering
    four task types:
      1. Style imitation  – "Generate a friend quote"  → each quote
      2. Mutation task    – "Rewrite slightly"          → alternate form
      3. Completion task  – "Complete: {first words}"  → full quote
      4. Chatbot task     – "Respond to: {topic}"      → thematically matched quote
    """
    pairs = []

    for quote in quotes:
        words = quote.split()

        # 1. Style imitation
        pairs.append({
            "instruction": "Generate one short, casual friend quote.",
            "response": quote,
        })

        # 2. Mutation task (use the quote itself as both source and target;
        #    the model learns the style — we rely on temperature for variety)
        pairs.append({
            "instruction": (
                f"Rewrite this quote with 2-3 words changed but keep the same vibe:\n{quote}"
            ),
            "response": quote,
        })

        # 3. Completion task
        if len(words) >= 4:
            num_words = random.randint(2, min(4, len(words) - 1))
            fragment = " ".join(words[:num_words])
            pairs.append({
                "instruction": f'Complete this quote fragment: "{fragment}..."',
                "response": quote,
            })

    # 4. Chatbot task — pair each quote with a topic extracted from its content
    #    (simple heuristic: use the longest word as the "topic")
    for quote in random.sample(quotes, min(50, len(quotes))):
        long_words = [w.strip('.,!?"\'') for w in quote.split() if len(w) > 5]
        topic = random.choice(long_words) if long_words else "life"
        pairs.append({
            "instruction": f"Respond to this topic as a casual friend: {topic}",
            "response": quote,
        })

    random.shuffle(pairs)
    return pairs


def format_chat(tokenizer, instruction: str, response: str) -> dict:
    """Format an instruction–response pair using the Qwen chat template."""
    messages = [
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]
    # Render full conversation including the response (for training)
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    # Render prompt-only to find where the response starts
    prompt_only = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return {"full_text": full_text, "prompt_text": prompt_only}


class InstructionDataset(Dataset):
    def __init__(self, pairs: list[dict], tokenizer, max_length: int = 256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        for pair in pairs:
            fmt = format_chat(tokenizer, pair["instruction"], pair["response"])
            full_enc = tokenizer(
                fmt["full_text"],
                max_length=max_length,
                truncation=True,
                padding=False,
            )
            prompt_len = len(tokenizer(
                fmt["prompt_text"],
                max_length=max_length,
                truncation=True,
                padding=False,
            )["input_ids"])

            input_ids = full_enc["input_ids"]
            labels = [-100] * prompt_len + input_ids[prompt_len:]

            self.samples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(full_enc["attention_mask"], dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train(quotes_file: str, output_dir: str, num_epochs: int = 5):
    quotes_path = Path(quotes_file)
    if not quotes_path.exists():
        raise FileNotFoundError(f"Quotes file not found: {quotes_file}")

    with open(quotes_path, encoding="utf-8") as f:
        quotes = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(quotes)} quotes")

    print(f"Loading base model: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )

    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    pairs = build_instruction_pairs(quotes)
    print(f"Built {len(pairs)} instruction pairs")

    dataset = InstructionDataset(pairs, tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    print("Starting LoRA training…")
    trainer.train()
    print("Training complete.")

    # ------------------------------------------------------------------
    # Merge LoRA into base weights and save a standalone model directory
    # ------------------------------------------------------------------
    print("Merging LoRA weights into base model…")
    lora_checkpoint = os.path.join(output_dir, "lora_adapter")
    model.save_pretrained(lora_checkpoint)
    tokenizer.save_pretrained(lora_checkpoint)

    # Reload base + merge
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    merged_model = PeftModel.from_pretrained(base_model, lora_checkpoint)
    merged_model = merged_model.merge_and_unload()

    merged_output = os.path.join(output_dir, "merged")
    merged_model.save_pretrained(merged_output)
    tokenizer.save_pretrained(merged_output)

    print(f"Merged model saved to: {merged_output}")
    print("Copy this directory to your Jetson Nano and point MODEL_PATH at it.")

    return merged_model, tokenizer


# ---------------------------------------------------------------------------
# Quick inference check
# ---------------------------------------------------------------------------


def sample_generation(model, tokenizer, prompt_text: str = "Generate one short, casual friend quote."):
    messages = [{"role": "user", "content": prompt_text}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            temperature=0.85,
            top_p=0.9,
            do_sample=True,
        )
    result = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return result.strip()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-0.5B-Instruct with LoRA")
    parser.add_argument("--quotes", default="quotes.txt", help="Path to quotes file (one per line)")
    parser.add_argument("--output", default="./friend_quotes_model_qwen", help="Output directory")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    args = parser.parse_args()

    model, tokenizer = train(args.quotes, args.output, args.epochs)

    print("\nSample generated quote:")
    print(sample_generation(model, tokenizer))
