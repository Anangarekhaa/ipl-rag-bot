from pinecone import Pinecone                                                                                
from sentence_transformers import SentenceTransformer
from backend.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_MODEL

class PineconeTool:
    def __init__(self):
        self.pinecone = Pinecone(api_key=PINECONE_API_KEY)
                                                                
        self.index_name = PINECONE_INDEX_NAME
        self.index = self.pinecone.Index(self.index_name)
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_query(self, query: str):
        return self.model.encode(query).tolist()

    def search(self, query_vector: list, top_k: int = 5) -> list:
        try:
            response = self.index.query(
                vector=query_vector,
                top_k=top_k,
                include_metadata=True
            )
                                                                 
            if response and hasattr(response, 'matches') and isinstance(response.matches, list):
                 return [{'id': match.id, 'score': match.score, 'metadata': match.metadata} for match in response.matches]
            else:
                 print("Pinecone query returned no matches or an unexpected format.")
                 return []
        except Exception as e:
            print(f"Pinecone search error: {e}")
            return []
