import os
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments
from torch.utils.data import Dataset

class SimpleQuoteDataset(Dataset):
    def __init__(self, tokenizer, quotes, max_length=128):
        self.tokenizer = tokenizer
        self.quotes = quotes
        self.max_length = max_length
        
        # Tokenize all quotes in advance
        self.encodings = []
        for quote in quotes:
            # Add a special token to mark the end of each quote
            input_ids = tokenizer.encode(quote + tokenizer.eos_token, 
                                         add_special_tokens=True,
                                         max_length=max_length,
                                         truncation=True)
            self.encodings.append(input_ids)
    
    def __len__(self):
        return len(self.encodings)
    
    def __getitem__(self, idx):
        item = {"input_ids": torch.tensor(self.encodings[idx], dtype=torch.long)}
        item["labels"] = item["input_ids"].clone()
        return item
    
def train_quote_model(quotes_file, output_dir="./friend_quotes_model", num_epochs=20):
    """
    Train a GPT-2 model on a list of quotes using a simple custom dataset.
    
    Args:
        quotes_file: Path to the text file containing quotes (one per line)
        output_dir: Directory to save the trained model
        num_epochs: Number of training epochs
    """
    # Load quotes
    print(f"Loading quotes from {quotes_file}...")
    if not os.path.exists(quotes_file):
        raise FileNotFoundError(f"Quotes file not found: {quotes_file}")
    
    with open(quotes_file, 'r', encoding='utf-8') as f:
        quotes = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(quotes)} quotes")
    if len(quotes) == 0:
        raise ValueError("No quotes found in the file")
    
    print("Sample quotes:")
    for i, quote in enumerate(quotes[:3]):
        print(f"  {i+1}. {quote}")
    
    # Initialize tokenizer and model
    print("Initializing tokenizer and model...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create dataset
    print("Creating dataset...")
    dataset = SimpleQuoteDataset(tokenizer, quotes)
    print(f"Created dataset with {len(dataset)} examples")
    
    # Verify dataset
    print("Verifying dataset...")
    example = dataset[0]
    print(f"Example input_ids shape: {example['input_ids'].shape}")
    
    # Decode an example to check
    print("Sample input decoded:")
    print(tokenizer.decode(example['input_ids']))
    
    # Data collator
    print("Setting up data collator...")
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )
    
    # Training arguments
    print("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=1,  # Start with small batch size
        save_steps=len(dataset),  # Save once per epoch
        save_total_limit=2,
        prediction_loss_only=True,
        logging_steps=10,
        fp16=False,
    )
    
    # Trainer
    print("Setting up trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset,
    )
    
    # Train model
    print("Starting training...")
    try:
        trainer.train()
        print("Training completed successfully!")
        trainer.save_model()
        print(f"Model saved to {output_dir}")
        return model, tokenizer
    except Exception as e:
        print(f"Training failed with error: {str(e)}")
        raise


def generate_quote(model, tokenizer, prompt="", max_length=50, temperature=0.8):
    """Generate a quote using the trained model."""
    try:
        inputs = tokenizer.encode(prompt, return_tensors="pt")
        
        outputs = model.generate(
            inputs, 
            max_length=max_length, 
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            no_repeat_ngram_size=2,
            do_sample=True
        )
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        print(f"Quote generation failed: {str(e)}")
        return "Error generating quote."


if __name__ == "__main__":
    quotes_file = "training/quotes.txt"
    
    try:
        # Train model
        model, tokenizer = train_quote_model(quotes_file)
        
        # Generate a sample quote
        sample_quote = generate_quote(model, tokenizer)
        print("\nGenerated quote:")
        print(sample_quote)
    except Exception as e:
        print(f"Error: {str(e)}")