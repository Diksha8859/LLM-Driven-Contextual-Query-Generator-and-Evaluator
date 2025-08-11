import json
import os
import time
import logging
from tqdm import tqdm
import groq
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

FILE_PATH = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/data/dataset.json"
QUERY_OUTPUT_PATH = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/results_data/predicted_queries.json"
OUTPUT_DIR = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/results_data"

GROQ_MODEL = "llama3-8b-8192"
API_KEY = os.getenv("GROQ_API_KEY")
BATCH_SIZE = 5
RETRIES = 5
INITIAL_DELAY = 5
SLEEP_BETWEEN_BATCHES = 2

client = groq.Client(api_key=API_KEY)

def generate_response(prompt, retries=RETRIES, initial_delay=INITIAL_DELAY):
    """Generate response from the LLM with retry mechanism."""
    delay = initial_delay
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=150
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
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
