# LAB 8: Chatbot Using Llama-2 with LangChain and Hugging Face

!pip install -U transformers
!pip install -q accelerate bitsandbytes
!pip install -q langchain langchain-core langchain-huggingface
!pip install -q huggingface_hub

import torch

if torch.cuda.is_available():
    print("GPU is available")
    print(torch.cuda.get_device_name(0))
else:
    print("GPU is not available")

from huggingface_hub import login
from getpass import getpass

hf_token = getpass("Enter your Hugging Face token: ")

login(token=hf_token)

print("Hugging Face login completed!")

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import GatedRepoError

model_id = "meta-llama/Llama-2-7b-chat-hf"

try:
    hf_hub_download(
        repo_id=model_id,
        filename="config.json",
        token=True
    )
    print("LLaMA-2 access confirmed!")

except GatedRepoError:
    raise SystemExit("LLaMA-2 access is still pending or not approved. "
                     "Request access on the model page and run this cell again.")

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)

print("LLaMA-2 chat model loaded successfully!")
print("Model:", model_id)
print("GPU memory used (GB):", round(torch.cuda.memory_allocated() / 1e9, 2))

from transformers import pipeline

text_generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=200,
    do_sample=True,
    temperature=0.7,
    return_full_text=False,
    pad_token_id=tokenizer.eos_token_id
)

print("Text generation pipeline created!")

from langchain_huggingface import HuggingFacePipeline

llm = HuggingFacePipeline(
    pipeline=text_generator
)

print("LLaMA-2 connected with LangChain!")

from langchain_core.prompts import PromptTemplate

prompt_template = PromptTemplate.from_template(
    "[INST] <<SYS>>\n"
    "You are a helpful educational assistant. "
    "Answer the following question in simple language.\n"
    "<</SYS>>\n\n"
    "{question} [/INST]"
)

print("Prompt template created!")

chatbot_chain = prompt_template | llm

print("Chatbot chain created successfully!")

question = "What is Generative AI? Explain with an example."

response = chatbot_chain.invoke({
    "question": question
})

print("User:", question)
print("Chatbot:", response)

questions = [
    "What is Artificial Intelligence?",
    "Explain Machine Learning in simple language.",
    "What is Generative AI? Give two examples.",
    "You are a mathematics tutor who explains problems step by step.",
    "You are a Java programming assistant who explains code simply.",
    "You are a college admission assistant who answers admission-related questions.",
]

for q in questions:
    answer = chatbot_chain.invoke({"question": q})
    print("\nYou:", q)
    print("Chatbot:", answer.strip())

print("Welcome to LLaMA-2 Chatbot!")
print("Type 'exit' to stop the chatbot.")

while True:
    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    if not question:
        continue

    try:
        response = chatbot_chain.invoke({
            "question": question
        })
        print("\nChatbot:", response)

    except Exception as e:
        print("Error generating response:", e)

# Algorithm
# 1. Start. Enable the GPU, then install and import the libraries.
# 2. Log in to Hugging Face with an access token.
# 3. Load LLaMA-2-7B-chat with 4-bit quantization.
# 4. Create a text generation pipeline and wrap it in LangChain.
# 5. Create a prompt template and join it to the model as a chain.
# 6. Read the user's question.
# 7. If it is exit, stop. Otherwise generate and print the answer, then go to step 6.
