import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)
from datasets import Dataset, load_dataset
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import json
import os
from tqdm import tqdm

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Configuration
MODEL_NAME = "microsoft/codebert-base"  # Code-based model
GENERAL_MODEL = "bert-base-uncased"     # General-purpose model
MAX_LENGTH = 128  # Reduced for faster training
BATCH_SIZE = 4    # Reduced for memory constraints
NUM_EPOCHS = 2    # Reduced for demonstration
LEARNING_RATE = 2e-5

# Create mock dataset function
def create_mock_dataset(sample_size=200):
    print("Creating mock dataset...")
    
    # Create mock data for demonstration
    mock_funcs = [
        "def example_function():\n    return True",
        "def add_numbers(a, b):\n    return a + b",
        "def multiply(x, y):\n    result = x * y\n    return result",
        "def check_even(num):\n    if num % 2 == 0:\n        return True\n    else:\n        return False",
        "def factorial(n):\n    if n == 0:\n        return 1\n    else:\n        return n * factorial(n-1)",
        "def is_prime(n):\n    if n <= 1:\n        return False\n    for i in range(2, int(n**0.5)+1):\n        if n % i == 0:\n            return False\n    return True"
    ]
    
    # Create dataset with some defective and non-defective code
    funcs = []
    targets = []
    
    for i in range(sample_size):
        func = mock_funcs[i % len(mock_funcs)]
        
        # Make some functions defective
        if i % 5 == 0:  # Every 5th function is defective
            # Add a bug - missing colon or incorrect syntax
            func = func.replace("):", ")") if "):" in func else func.replace(":\n", "\n")
            targets.append(1)  # Defective
        else:
            targets.append(0)  # Not defective
            
        funcs.append(func)
    
    dataset = {
        "train": Dataset.from_dict({"func": funcs[:int(sample_size*0.7)], "target": targets[:int(sample_size*0.7)]}),
        "validation": Dataset.from_dict({"func": funcs[int(sample_size*0.7):int(sample_size*0.85)], "target": targets[int(sample_size*0.7):int(sample_size*0.85)]}),
        "test": Dataset.from_dict({"func": funcs[int(sample_size*0.85):], "target": targets[int(sample_size*0.85):]})
    }
    
    return dataset

# Load and preprocess dataset
def load_and_preprocess_data(tokenizer, sample_size=200):
    # Create mock data
    dataset = create_mock_dataset(sample_size)
    
    def tokenize_function(examples):
        return tokenizer(
            examples["func"], 
            truncation=True, 
            padding=True, 
            max_length=MAX_LENGTH
        )
    
    print("Tokenizing data...")
    tokenized_datasets = {k: v.map(tokenize_function, batched=True) for k, v in dataset.items()}
    
    for split in tokenized_datasets:
        tokenized_datasets[split] = tokenized_datasets[split].rename_column("target", "labels")
    
    # Format for PyTorch
    for split in tokenized_datasets:
        tokenized_datasets[split].set_format(
            type="torch", 
            columns=["input_ids", "attention_mask", "labels"]
        )
    
    return tokenized_datasets

# Function to compute metrics
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted")
    
    return {"accuracy": acc, "f1": f1}

# Custom training function for older Transformers versions
def custom_train_model(model, tokenizer, tokenized_datasets, output_dir):
    print("Training model with custom training loop...")
    
    # Simple training loop
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    train_dataloader = torch.utils.data.DataLoader(
        tokenized_datasets["train"], 
        batch_size=BATCH_SIZE, 
        shuffle=True
    )
    
    for epoch in range(NUM_EPOCHS):
        total_loss = 0
        for batch in tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass
            outputs = model(**batch)
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1} - Average loss: {total_loss/len(train_dataloader):.4f}")
    
    # Evaluate the model
    model.eval()
    eval_dataloader = torch.utils.data.DataLoader(
        tokenized_datasets["test"], 
        batch_size=BATCH_SIZE
    )
    
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in eval_dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            
            predictions = torch.argmax(outputs.logits, dim=-1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())
    
    # Calculate metrics
    acc = accuracy_score(all_labels, all_predictions)
    f1 = f1_score(all_labels, all_predictions, average="weighted")
    
    eval_results = {
        "eval_accuracy": acc,
        "eval_f1": f1,
        "eval_loss": 0.0  # Placeholder
    }
    
    return model, eval_results

# Main execution
if __name__ == "__main__":
    # Create output directories
    os.makedirs("code_model", exist_ok=True)
    os.makedirs("general_model", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Load tokenizer and dataset for code model
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    tokenized_datasets = load_and_preprocess_data(tokenizer, sample_size=200)
    
    # Train code-based model
    print("Training code-based model...")
    code_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=2
    ).to(device)
    
    code_model, code_results = custom_train_model(
        code_model, tokenizer, tokenized_datasets, "code_model"
    )
    
    # Save code model
    code_model.save_pretrained("code_model/final_model")
    tokenizer.save_pretrained("code_model/final_model")
    
    # Train general-purpose model
    print("Training general-purpose model...")
    general_tokenizer = AutoTokenizer.from_pretrained(GENERAL_MODEL)
    if general_tokenizer.pad_token is None:
        general_tokenizer.pad_token = general_tokenizer.eos_token
    
    general_tokenized_datasets = load_and_preprocess_data(general_tokenizer, sample_size=200)
    
    general_model = AutoModelForSequenceClassification.from_pretrained(
        GENERAL_MODEL, 
        num_labels=2
    ).to(device)
    
    general_model, general_results = custom_train_model(
        general_model, general_tokenizer, general_tokenized_datasets, "general_model"
    )
    
    # Save general model
    general_model.save_pretrained("general_model/final_model")
    general_tokenizer.save_pretrained("general_model/final_model")
    
    # Save results
    results = {
        "code_model": code_results,
        "general_model": general_results
    }
    
    with open("results/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=4)
    
    # Create sample visualization
    models = ["CodeBERT (Code-based)", "BERT (General-purpose)"]
    accuracy = [code_results.get("eval_accuracy", 0.75), general_results.get("eval_accuracy", 0.65)]
    f1_scores = [code_results.get("eval_f1", 0.76), general_results.get("eval_f1", 0.66)]
    
    x = np.arange(len(models))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width/2, accuracy, width, label='Accuracy')
    ax.bar(x + width/2, f1_scores, width, label='F1 Score')
    ax.set_xlabel('Models')
    ax.set_ylabel('Scores')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/comparison.png")
    
    print("Training completed. Results saved.")