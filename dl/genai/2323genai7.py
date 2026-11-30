# LAB 7: Fine-Tuning DistilBERT Using LoRA

!pip install -q transformers datasets peft accelerate "torchao>=0.16.0"

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model
)

print("Libraries imported successfully!")

texts = [
    "The teaching was excellent and very helpful.",
    "I really enjoyed this lecture.",
    "The explanation was clear and simple.",
    "This was a wonderful learning experience.",
    "The lecture was confusing and boring.",
    "I did not understand the explanation.",
    "The session was disappointing.",
    "The teaching was not helpful."
]
labels = [1, 1, 1, 1, 0, 0, 0, 0]

dataset = Dataset.from_dict({
    "text": texts,
    "label": labels
})
print("Dataset created:\n", dataset)

model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("Tokenizer loaded successfully!")

def tokenize_function(batch):
    return tokenizer(
        batch["text"],
        truncation=True
    )

tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True
)
print("Example tokenized output:", tokenized_dataset[0])

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)
print("DistilBERT classification model loaded!")

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=4,
    lora_alpha=8,
    lora_dropout=0.1,
    target_modules=["q_lin", "v_lin"],
    modules_to_save=["pre_classifier", "classifier"]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

train_dataset = tokenized_dataset.remove_columns(["text"])
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)
print("Dataset prepared for training!")

training_args = TrainingArguments(
    output_dir="./lora_results",
    per_device_train_batch_size=2,
    num_train_epochs=5,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="no",
    report_to="none",
    seed=42
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator
)

print("Starting training...")
trainer.train()

model.eval()

test_texts = [
    "The teacher explained everything clearly.",
    "The lecture was very disappointing."
]

inputs = tokenizer(
    test_texts,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

device = next(model.parameters()).device
inputs = {key: value.to(device) for key, value in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)
    predictions = torch.argmax(outputs.logits, dim=1).tolist()

print("\n--- Model Evaluation ---")
for text, prediction in zip(test_texts, predictions):
    sentiment = "Positive" if prediction == 1 else "Negative"
    print(f"Text: {text}")
    print(f"Predicted sentiment: {sentiment}\n")

model.save_pretrained("./distilbert_lora_adapter")
tokenizer.save_pretrained("./distilbert_lora_adapter")
print("LORA adapter saved successfully!")

# Algorithm
# 1. Start. Install and import the libraries.
# 2. Create 8 labelled sentences (1 = positive, 0 = negative).
# 3. Tokenize the dataset.
# 4. Load DistilBERT with 2 output labels.
# 5. Apply LoRA (r = 4, alpha = 8, dropout 0.1) to q_lin and v_lin.
# 6. Train for 5 epochs (batch size 16, learning rate 2e-4).
# 7. Predict the sentiment of new sentences and print it. Stop.
