# LAB 2: Prompt Engineering Using DistilGPT-2

from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

print("Model loaded successfully!")

def generate_text(prompt, max_length=100):
    inputs = tokenizer(prompt, return_tensors="pt")

    outputs = model.generate(
        **inputs,
        max_length=max_length,
        do_sample=True,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )

    generated_text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
    return generated_text

prompt1 = "Artificial intelligence is"
result1 = generate_text(prompt1)

print("Prompt:")
print(prompt1)

print("\nGenerated Text:")
print(result1)

prompt2 = "My favorite hobby is"
result1 = generate_text(prompt2)

print("Prompt:")
print(prompt2)

print("\nGenerated Text:")
print(result1)

prompt3 = "Benefits of Yoga"
result1 = generate_text(prompt3)

print("Prompt:")
print(prompt3)

print("\nGenerated Text:")
print(result1)

prompt4 = "Once upon a Time"
result1 = generate_text(prompt4)

print("Prompt:")
print(prompt4)

print("\nGenerated Text:")
print(result1)

prompt = "Write a short paragraph about Artifiacal Intelligence"
result1 = generate_text(prompt)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(result1)

prompt = "Summarize about Artificial Intelligence"
result1 = generate_text(prompt)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(result1)

prompt = "What is Artificial Intelligence"
result1 = generate_text(prompt)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(result1)

prompt = "Explain Artificial Intelligence in Simple Words"
result1 = generate_text(prompt)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(result1)

prompt = "Explain Artificial Intelligence. Give me 3 Simple Points"
result1 = generate_text(prompt)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(result1)

prompt = "In the prompt give role task and target audience"
result1 = generate_text(prompt)

print("Prompt:")
print(prompt)

print("\nGenerated Text:")
print(result1)

# Algorithm
# 1. Start. Install and import the libraries.
# 2. Load the DistilGPT-2 tokenizer and model.
# 3. Define a function that tokenizes a prompt, generates text (temperature 0.7) and decodes it.
# 4. Create a list of basic prompts and a list of instruction-based prompts.
# 5. Pass each prompt to the function and print the output.
# 6. Compare the responses. Stop.
