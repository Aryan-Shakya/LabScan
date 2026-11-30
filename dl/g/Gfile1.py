# LAB 1: Text Generation and Text Classification Using Pre-trained Language Models

!pip -q install transformers torch matplotlib

import torch
import matplotlib.pyplot as plt
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification
)

print("Libraries imported successfully!")

model_name = "gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

print("GPT-2 model loaded successfully!")

def generate_text(prompt, max_new_tokens=60):

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return generated_text

print("Text generation function created successfully!")

prompts = [
    "Artificial intelligence is",
    "Generative AI can help students by",
    "Once upon a time",
    "The future of robotics is",
    "Machine learning is an important technology."
]

for i, prompt in enumerate(prompts, start=1):

    result = generate_text(prompt)

    print(f"\nExperiment {i}")
    print("Prompt:")
    print(prompt)

    print("\nGenerated Text:")
    print(result)

    print("-" * 70)

classifier_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

classifier_tokenizer = AutoTokenizer.from_pretrained(classifier_name)

classifier_model = AutoModelForSequenceClassification.from_pretrained(
    classifier_name
)

print("Discriminative model loaded successfully!")

def classify_text(text):

    inputs = classifier_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = classifier_model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    labels = [
        classifier_model.config.id2label[i]
        for i in range(len(probabilities))
    ]

    scores = {
        label: probability.item()
        for label, probability in zip(labels, probabilities)
    }

    predicted_label = max(scores, key=scores.get)

    return predicted_label, scores

sample_texts = [
    "Generative AI is an exciting technology.",
    "The results were disappointing and confusing.",
    "Learning artificial intelligence is useful."
]

for text in sample_texts:

    label, scores = classify_text(text)

    print("\nInput Text:", text)
    print("Predicted Sentiment:", label)
    print("Classification Scores:", {
        key: round(value, 4)
        for key, value in scores.items()
    })

prompt = "Artificial intelligence can improve education by"

generated_output = generate_text(prompt, max_new_tokens=50)

predicted_label, scores = classify_text(generated_output)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

axes[0].axis("off")
axes[0].set_title("Generative Model: GPT-2", fontsize=13, weight="bold")

axes[0].text(
    0.02,
    0.95,
    "Input Prompt:\n" + prompt + "\n\nGenerated Output:\n" + generated_output,
    ha="left",
    va="top",
    wrap=True,
    fontsize=10,
    transform=axes[0].transAxes
)

labels = list(scores.keys())
values = list(scores.values())

bars = axes[1].bar(labels, values)

axes[1].set_title(
    "Discriminative Model: Sentiment Classification",
    fontsize=12,
    weight="bold"
)
axes[1].set_xlabel("Sentiment Label")
axes[1].set_ylabel("Prediction Probability")
axes[1].set_ylim(0, 1)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, values):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value:.3f}",
        ha="center"
    )

plt.tight_layout()
plt.show()

print("\nGenerated Text:")
print(generated_output)

print("\nPredicted Sentiment:", predicted_label)
print("Prediction Scores:", {
    key: round(value, 4)
    for key, value in scores.items()
})

print("GENERATIVE vs DISCRIMINATIVE MODELS")
print("=" * 60)

print("\nGenerative Model:")
print("Model Name: GPT-2")
print("Purpose: Generate new text based on an input prompt.")
print("Generated Output:")
print(generated_output)

print("\nDiscriminative Model:")
print("Model Name: DistilBERT Sentiment Classifier")
print("Purpose: Classify text into predefined sentiment categories.")
print("Predicted Label:", predicted_label)
print("Prediction Scores:", {
    key: round(value, 4)
    for key, value in scores.items()
})

print("\nComparison completed successfully!")

# Algorithm
# 1. Start. Install and import transformers, torch and matplotlib.
# 2. Load the GPT-2 tokenizer and model.
# 3. Tokenize the input prompt.
# 4. Generate up to 50 new tokens using sampling (temperature 0.8, top-k 50).
# 5. Decode and print the generated text.
# 6. Load the DistilBERT sentiment pipeline and classify the sample sentences.
# 7. Get the scores for both classes and plot them as a bar chart.
# 8. Compare the generative and discriminative outputs. Stop.
