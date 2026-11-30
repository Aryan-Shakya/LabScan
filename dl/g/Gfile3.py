# LAB 3: Prompt Comparison Between DistilGPT-2 and GPT-2

from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer_distil = AutoTokenizer.from_pretrained("distilgpt2")
model_distil = AutoModelForCausalLM.from_pretrained("distilgpt2")

tokenizer_gpt2 = AutoTokenizer.from_pretrained("gpt2")
model_gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")

print("Both models loaded successfully!")

def run_prompt_comparison(prompt):
    print(f"--- PROMPT ---\n{prompt}\n")

    def generate(model, tokenizer):
        inputs = tokenizer(prompt, return_tensors="pt")
        outputs = model.generate(
            **inputs,
            max_length=300,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    print(">>> RUN 1: DISTILGPT-2 <<<")
    print(generate(model_distil, tokenizer_distil) + "\n")

    print(">>> RUN 2: DISTILGPT-2 (Testing variations) <<<")
    print(generate(model_distil, tokenizer_distil) + "\n")

    print(">>> RUN 3: GPT-2 (Different Model) <<<")
    print(generate(model_gpt2, tokenizer_gpt2) + "\n")

prompt1 = "1. What is Artificial Intelligence?"
run_prompt_comparison(prompt1)

prompt2 = "2. Explain how Artificial Intelligence is used in education. Give three examples"
run_prompt_comparison(prompt2)

prompt3 = "3. A student has 5 books. She buys 3 more books and then gives 2 books to her friend. How many books does she have now?"
run_prompt_comparison(prompt3)

prompt4 = "4. Solve the following problem step by step. Give a short explanation for each step and then provide the final answer. A student has 15 books. She buys 8 more books and then gives 4 books to her friend. How many books does she have now?"
run_prompt_comparison(prompt4)

prompt5 = "5. Solve this problem step by step. Show the important calculation at each step. Then give the final answer. A shop offers a 20% discount on a ₹1,500 laptop bag. After the discount, an additional ₹100 delivery charge is added. What is the final amount the customer pays?"
run_prompt_comparison(prompt5)

prompt6 = "6. You are a friendly mathematics teacher. Explain the following problem to a beginner student. Use simple language and show the important calculation. A shop offers a 20% discount on a ₹1,500 laptop bag. After the discount, an additional ₹100 delivery charge is added. What is the final amount the customer pays?"
run_prompt_comparison(prompt6)

prompt7 = "7. You are an experienced mathematics teacher teaching a beginner. Solve the following problem step by step. Explain each important calculation in simple language. Do not skip the calculation. At the end, clearly state the final answer. Problem: A shop offers a 20% discount on a ₹1,500 laptop bag. After the discount, an additional ₹100 delivery charge is added. What is the final amount the customer pays?"
run_prompt_comparison(prompt7)

prompt8 = "8. Act as an experienced computer science teacher. Explain how Artificial Intelligence is used in education to a first-year college student who has no previous knowledge of AI. Give three real-life examples. Use simple language and short paragraphs."
run_prompt_comparison(prompt8)

prompt9 = "9. Explain how Artificial Intelligence can be used to predict student performance. Provide the explanation as a clear sequence of steps. Step 1: Identify the data required. Step 2: Explain how the data is processed. Step 3: Explain how an AI model can learn from the data. Step 4: Explain how the model makes a prediction. Step 5: Give a simple example. Keep the explanation beginner-friendly."
run_prompt_comparison(prompt9)

prompt10 = "10. Act as an experienced computer science teacher. You are explaining Artificial Intelligence to a beginner. Explain how AI can be used to predict student performance. Organize your answer into the following steps: 1. Identify the required data. 2. Explain how the data is prepared. 3. Explain how the AI model learns from the data. 4. Explain how the model generates a prediction. 5. Give a simple real-life example. 6. Mention one limitation of this approach. Use simple language. Do not use unnecessary technical terminology. Finish with a short conclusion."
run_prompt_comparison(prompt10)

# Algorithm
# 1. Start. Install and import the libraries.
# 2. Load the Qwen2.5-Coder-1.5B-Instruct tokenizer and model.
# 3. Define the text generation function.
# 4. Write basic, step-by-step, role-based, context-based and structured prompts.
# 5. Generate a response for each prompt (maximum length 300).
# 6. Manually evaluate each response for correctness, clarity and structure. Stop.
