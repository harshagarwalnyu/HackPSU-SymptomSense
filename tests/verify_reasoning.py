
import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock

# Adjust path to include project root
import sys
import os
sys.path.append(os.getcwd())

from backend.app.agents.graph import build_graph
from backend.app.core.settings import Settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def main():
    print("--- Starting Verification of Reasoning Graph (Fixed) ---")

    # MOCK SERVICES
    mock_settings = Settings()
    
    # Mock Retriever (Synchronous!)
    mock_retriever = MagicMock()
    
    # Mock Chunk Object
    class MockChunk:
        def __init__(self, text, score, metadata):
            self.text = text
            self.score = score
            self.metadata = metadata

    # Scenario 1: Returns docs
    mock_retriever.retrieve.return_value = [
        MockChunk(text="Ibuprofen can worsen CKD.", score=0.9, metadata={"source": "doc1"})
    ]
    
    # Mock Gemini (LLM) - SYNCHRONOUS
    # rag_service.py: generate_content and generate_with_fallback are sync methods
    mock_gemini = MagicMock()
    
    # Mock response for reasoning (generate_content returns object with .text)
    mock_response = MagicMock()
    mock_response.text = "ANALYSIS: The documents say X.\nSTRATEGY: Mention X."
    mock_gemini.generate_content.return_value = mock_response
    
    # Mock response for final generation (generate_with_fallback returns str)
    mock_gemini.generate_with_fallback.return_value = '{"answer": "Final Answer", "citations": [], "follow_up": [], "warnings": []}'

    # Mock Brave (Web Search) - ASYNC
    # web_search.py: await brave_service.search_medical_web(...)
    mock_brave = AsyncMock()
    mock_brave.search_medical_web.return_value = [{"title": "Web Result", "url": "http://example.com", "description": "Web Snippet content"}]
    mock_brave.extract_snippets.return_value = ["Web Snippet content"]
    mock_brave.deduplicate_with_rag.return_value = [{"title": "Web Result", "url": "http://example.com"}]

    # Build Graph
    graph = build_graph(
        settings=mock_settings,
        retriever=mock_retriever, # MagicMock (sync)
        gemini=mock_gemini,       # MagicMock (sync)
        vit=MagicMock(),
        brave_service=mock_brave, # AsyncMock (for async methods)
        confidence_service=MagicMock(),
        nlg_service=MagicMock(),
        hitl_service=MagicMock(),
        orchestrator=MagicMock(),
    )

    # TEST CASE 1: Standard Reasoning Flow
    print("\n[TEST 1] Standard Reasoning Flow (RAG hits)")
    initial_state = {
        "text_query": "Is Ibuprofen safe for CKD?",
        "task_types": ["document_query"], # Force path to document_rag
    }
    
    # Run the graph
    events = []
    async for event in graph.astream(initial_state):
        for key, value in event.items():
            print(f"-> Node: {key}")
            events.append(key)
            if key == "reasoning":
                print(f"   Trace: {value.get('reasoning_trace')}")
            if key == "final_generation":
                print(f"   Answer: {value.get('final_answer')}")

    # Check sequence
    if "reasoning" in events and "final_generation" in events:
         print("✅ Test 1 Passed: Reasoning node executed.")
    else:
         print("❌ Test 1 Failed: Reasoning node missing.")

    # TEST CASE 2: Self-Correction (Fallback Search)
    print("\n[TEST 2] Self-Correction Flow (RAG miss)")
    
    mock_retriever_empty = MagicMock()
    mock_retriever_empty.retrieve.return_value = [] # Empty results
    
    graph_2 = build_graph(
        settings=mock_settings,
        retriever=mock_retriever_empty, 
        gemini=mock_gemini,
        vit=MagicMock(),
        brave_service=mock_brave,
        confidence_service=MagicMock(),
        nlg_service=MagicMock(),
        hitl_service=MagicMock(),
        orchestrator=MagicMock(),
    )
    
    input_state_2 = {
        "text_query": "Unknown disease X treatment",
        "task_types": ["document_query"],
    }

    events_2 = []
    async for event in graph_2.astream(input_state_2):
        for key, value in event.items():
            print(f"-> Node: {key}")
            events_2.append(key)
            if key == "reasoning":
                needs_search = value.get("needs_fallback_search")
                print(f"   Needs Search: {needs_search}")
    
    # Expected: document_rag -> reasoning -> web_search -> reasoning -> final_generation
    if "web_search" in events_2:
        print("✅ Test 2 Passed: Web Search triggered.")
    else:
        print("❌ Test 2 Failed: Web Search NOT triggered.")

if __name__ == "__main__":
    asyncio.run(main())
