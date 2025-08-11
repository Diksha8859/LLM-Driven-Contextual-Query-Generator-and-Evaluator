import json
import os
import time
import logging
import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

FILE_PATH = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/data/contextual_chat_dataset.json"
QUERY_OUTPUT_PATH = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/result/predicted_queries.json"
OUTPUT_DIR = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/result"

OLLAMA_MODEL = "llama3:8b"
BATCH_SIZE = 5
RETRIES = 5
INITIAL_DELAY = 5
SLEEP_BETWEEN_BATCHES = 2

OLLAMA_URL = "http://localhost:11434/api/generate" 

def generate_response(prompt, retries=RETRIES, initial_delay=INITIAL_DELAY):
    """Generate response using Ollama Llama 3 with retry mechanism."""
    delay = initial_delay
    for attempt in range(retries):
        try:
            response = requests.post(OLLAMA_URL, json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False})
            response.raise_for_status()  # Check for HTTP errors
            return response.json()["response"].strip()
        except requests.RequestException as e:
            logging.warning(f"Error: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)
            delay *= 2  
    return ""

def generate_contextual_queries(dataset):
    """Generates and saves contextual queries for evaluation."""
    results = []
    for i in tqdm(range(0, len(dataset), BATCH_SIZE), desc="Processing Queries", unit="batch"):
        batch = dataset[i:i + BATCH_SIZE]
        for data in batch:
            chat_history = data["chat_history"]
            current_query = data["current_query"]
            expected_query = data["contextual_query"]

            reformulation_prompt = f'''
            You are an **expert in query reformulation**. Convert the user's query into a self-contained version using chat history while preserving intent.
            
            ### **Input:**
            - **Chat History:** {json.dumps(chat_history, indent=2)}
            - **User Query:** "{current_query}"
            
            ### **Output:**
            Return only the **reformulated query**, nothing else.
            '''
            
            predicted_query = generate_response(reformulation_prompt)
            if not predicted_query:
                continue  

            results.append({
                "chat_history": chat_history,
                "current_query": current_query,
                "expected_contextual_query": expected_query,
                "predicted_contextual_query": predicted_query
            })
        
        logging.info("Sleeping for rate limit prevention...")
        time.sleep(SLEEP_BETWEEN_BATCHES)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(QUERY_OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=4)
    logging.info(f"Saved generated queries to {QUERY_OUTPUT_PATH}")

if __name__ == "__main__":
    with open(FILE_PATH, "r") as f:
        dataset = json.load(f)
    generate_contextual_queries(dataset)
