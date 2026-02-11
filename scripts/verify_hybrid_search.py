
import sys
import os

# Add backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.services.ai import GeminiClient
from app.config import Settings

def main():
    print("Testing Sparse Embedding...")
    
    settings = Settings()
    # We can instantiate GeminiClient even without API key if we only use embed_sparse (which uses local FastEmbed)
    # But GeminiClient.__init__ sets up Google Generative AI too.
    # The current implementation of embed_sparse lazily loads the model.
    
    client = GeminiClient(settings)
    
    text = "chest pain and shortness of breath"
    print(f"Embedding text: '{text}'")
    
    try:
        sparse_vec = client.embed_sparse(text)
        print("Sparse Vector Generated:")
        # Print first few non-zero elements
        print(f"Vector size (non-zero elements): {len(sparse_vec)}")
        print(f"Sample: {list(sparse_vec.items())[:5]}")
        
        if len(sparse_vec) > 0:
            print("SUCCESS: Sparse embedding works.")
        else:
            print("WARNING: Sparse embedding returned empty.")
            
    except Exception as e:
        print(f"Sparse embedding failed: {e}")
        # Could be model download issue or import error
        sys.exit(1)

if __name__ == "__main__":
    main()
