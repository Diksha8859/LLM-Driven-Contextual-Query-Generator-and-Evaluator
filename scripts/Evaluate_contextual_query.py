import json
import os
import logging
import groq
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

QUERY_OUTPUT_PATH = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/result/predicted_queries.json"
OUTPUT_DIR = "/home/shtlp_0010/Desktop/ContextualQuery_Evaluation/result"
EVAL_OUTPUT_PATH = os.path.join(OUTPUT_DIR, "evaluation_results.json")
MATCHED_RESULTS_PATH = os.path.join(OUTPUT_DIR, "matched_results.json")
MISMATCHED_RESULTS_PATH = os.path.join(OUTPUT_DIR, "mismatched_results.json")

GROQ_MODEL = "llama3-8b-8192"
API_KEY = os.getenv("GROQ_API_KEY")

client = groq.Client(api_key=API_KEY)

def generate_response(prompt):
    """Generate response from the LLM with retry mechanism."""
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logging.warning(f"Error generating response: {e}")
        return ""

def extract_json_response(response_text):
    """Safely extract JSON content from the response."""
    try:
        json_start = response_text.find("{")
        json_end = response_text.rfind("}")
        if json_start == -1 or json_end == -1:
            raise ValueError("No valid JSON found in response")
        json_data = response_text[json_start:json_end+1]
        return json.loads(json_data)
    except (json.JSONDecodeError, ValueError) as e:
        logging.error(f"Failed to parse LLM response: {response_text}")
        return {"match": False, "reasoning": f"Failed to parse response: {str(e)}"}

def evaluate_queries():
    """Evaluate generated contextual queries and save matched/mismatched results separately."""
    with open(QUERY_OUTPUT_PATH, "r") as f:
        generated_queries = json.load(f)
    
    results = []
    matched_results = []
    mismatched_results = []
    total, true_matches = 0, 0
    
    for data in tqdm(generated_queries, desc="Evaluating Queries", unit="query"):
        chat_history = data["chat_history"]
        current_query = data["current_query"]
        expected_query = data["expected_contextual_query"]
        predicted_query = data["predicted_contextual_query"]

        eval_prompt = f'''
        You are an AI specializing in **query similarity assessment**. Determine whether the **expected query** and **predicted query** have the same intent within the given chat history.
        
        ### **Input:**
        - **Chat History:** {json.dumps(chat_history, indent=2)}
        - **User Query:** "{current_query}"
        - **Expected Query:** "{expected_query}"
        - **Predicted Query:** "{predicted_query}"
        
        ### **Output:**
        ```json
        {{
            "match": true or false,
            "reasoning": "<concise explanation>"
        }}
        ```
        '''

        response_text = generate_response(eval_prompt)
        response_json = extract_json_response(response_text)
        match = response_json.get("match", False)
        reasoning = response_json.get("reasoning", "No explanation provided.")

        total += 1
        if match:
            true_matches += 1
            matched_results.append({
                "chat_history": chat_history,
                "current_query": current_query,
                "expected_contextual_query": expected_query,
                "predicted_contextual_query": predicted_query,
                "match": match,
                "reasoning": reasoning
            })
        else:
            mismatched_results.append({
                "chat_history": chat_history,
                "current_query": current_query,
                "expected_contextual_query": expected_query,
                "predicted_contextual_query": predicted_query,
                "match": match,
                "reasoning": reasoning
            })

        results.append({
            "chat_history": chat_history,
            "current_query": current_query,
            "expected_contextual_query": expected_query,
            "predicted_contextual_query": predicted_query,
            "match": match,
            "reasoning": reasoning
        })
    
    match_percentage = (true_matches / total) * 100 if total else 0
    false_percentage = 100 - match_percentage if total else 0
    logging.info(f"Match Percentage: {match_percentage:.2f}% | False Percentage: {false_percentage:.2f}%")
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Save overall evaluation results
    with open(EVAL_OUTPUT_PATH, "w") as f:
        json.dump({
            "match_percentage": match_percentage,
            "false_percentage": false_percentage,
            "results": results
        }, f, indent=4)
    
    # Save matched queries
    with open(MATCHED_RESULTS_PATH, "w") as f:
        json.dump(matched_results, f, indent=4)
    
    # Save mismatched queries
    with open(MISMATCHED_RESULTS_PATH, "w") as f:
        json.dump(mismatched_results, f, indent=4)

    logging.info(f"Saved evaluation results to {EVAL_OUTPUT_PATH}")
    logging.info(f"Saved matched results to {MATCHED_RESULTS_PATH}")
    logging.info(f"Saved mismatched results to {MISMATCHED_RESULTS_PATH}")

    print(f"Match Percentage: {match_percentage:.2f}% | False Percentage: {false_percentage:.2f}%")
    print(f"Matched queries saved to: {MATCHED_RESULTS_PATH}")
    print(f"Mismatched queries saved to: {MISMATCHED_RESULTS_PATH}")

if __name__ == "__main__":
    evaluate_queries()
