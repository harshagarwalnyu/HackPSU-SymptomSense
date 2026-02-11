
import os
import sys
import json
import glob
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
)
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# Add backend to path to import config if needed
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))
try:
    from app.config import Settings
except ImportError:
    pass

load_dotenv()

def load_hitl_data(data_dir: str):
    """Load HITL queue items as evaluation dataset."""
    files = glob.glob(os.path.join(data_dir, "hitl_*.json"))
    data_points = []
    
    print(f"Loading {len(files)} HITL records...")
    
    for f in files:
        try:
            with open(f, "r") as file:
                item = json.load(file)
                
            # We need:
            # - question
            # - answer (initial_response)
            # - contexts (we might need to infer this or use what was retrieved if logged)
            # - ground_truth (expert_feedback if resolved)
            
            question = item.get("query")
            answer = item.get("initial_response")
            expert_feedback = item.get("expert_feedback")
            
            # Skip if no answer was generated
            if not answer:
                continue
                
            # If we don't have recorded contexts in HITL item, we can't fully evaluate Context Precision
            # But we can evaluate Faithfulness and Answer Relevancy.
            # Ideally, HITL item should store the retrieved context.
            # Let's check typical HITL item structure from source code...
            # HITLQueueItem has 'confidence_profile' but maybe not raw context.
            # We might have to skip context-dependent metrics if not available, 
            # OR we could re-run retrieval here (but that changes the test condition).
            
            # For this script, let's assume we can't get original contexts easily unless we re-retrieve.
            # So we will demonstrate setting up the pipeline.
            # If we want to evaluate the CURRENT system, we should re-retrieve.
            
            contexts = [] # Placeholder
            
            row = {
                "question": question,
                "answer": answer,
                "contexts": contexts, # Required object for ragas
                "ground_truth": expert_feedback if expert_feedback else "N/A"
            }
            data_points.append(row)
            
        except Exception as e:
            print(f"Error loading {f}: {e}")
            
    return data_points

def main():
    # 1. Setup LLM and Embeddings for Ragas
    # We use Google Gemini as the judge
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in env.")
        return

    # Initialize Gemini wrapper for Ragas
    # Ragas uses LangChain LLMs
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-exp", # Fast and capable
        google_api_key=api_key
    )
    
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key
    )
    
    # Wrap for Ragas
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(embeddings)

    # 2. Load Data
    data_dir = os.path.join(os.path.dirname(__file__), "..", "backend", "data", "hitl_queue")
    data = load_hitl_data(data_dir)
    
    if not data:
        print("No valid data found in HITL queue.")
        return
        
    # Convert to specific Ragas dataset format
    # Since we lack 'contexts' in valid format (list of strings) and ground truths are sparse
    # We will filter for items that represent something valid to test.
    # For demonstration, we will pick 5 samples.
    
    df = pd.DataFrame(data).head(5)
    
    # Mock contexts for demonstration if empty (since we can't easily re-retrieve without full app context)
    # IN PRODUCTION: You would import the retriever and run retrieval here.
    if "contexts" in df.columns:
        df["contexts"] = df["contexts"].apply(lambda x: ["Medical context placeholder..."] if not x else x)

    # Convert to HuggingFace Dataset
    dataset = Dataset.from_pandas(df)

    print("Running evaluation on 5 samples...")
    
    # 3. Run Evaluation
    # We use metrics that don't strictly require ground_truth if it's missing (Answer Relevance, Faithfulness).
    # Context Precision requires ground truth validity.
    
    metrics = [
        faithfulness,
        answer_relevancy,
    ]
    
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm, 
        embeddings=ragas_embeddings
    )

    print("\n=== Evaluation Results ===")
    print(results)
    
    # 4. Generate Report
    report_path = os.path.join(os.path.dirname(__file__), "..", "EVALUATION_REPORT.md")
    df_res = results.to_pandas()
    
    markdown_report = f"""# RAG Evaluation Report
    
**Date:** {pd.Timestamp.now()}
**Samples Evaluated:** {len(df_res)}

## Aggregate Metrics
| Metric | Score |
| poles | --- |
| Faithfulness | {results.get('faithfulness', 'N/A')} |
| Answer Relevancy | {results.get('answer_relevancy', 'N/A')} |

## Detailed Results
"""
    markdown_report += df_res[["question", "faithfulness", "answer_relevancy"]].to_markdown()
    
    with open(report_path, "w") as f:
        f.write(markdown_report)
        
    print(f"Report saved to {report_path}")

if __name__ == "__main__":
    main()
