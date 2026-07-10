from rank_bm25 import BM25Okapi
import re                       
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from backend.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_MODEL

class BM25Tool:
    def __init__(self, corpus: list[str] = None):
        self.corpus = corpus if corpus is not None else []
        self.bm25 = None
        self.pinecone_index = None 
        
        if self.corpus:
            self.tokenize_corpus()

    def tokenize_corpus(self):
        tokenized_corpus = [self._tokenize(doc) for doc in self.corpus]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _tokenize(self, text: str) -> list[str]:
        text = text.lower()
        text = re.sub(r"'s", " is", text) 
        text = re.sub(r"'re", " are", text)
        text = re.sub(r"'ve", " have", text)
        text = re.sub(r"n't", " not", text)
        text = re.sub(r"'ll", " will", text)
        text = re.sub(r"'d", " would", text)
        text = re.sub(r"'m", " am", text)
        text = re.sub(r"'", "", text) 
        return re.findall(r'\b\w+\b', text)

    def add_documents(self, new_docs: list[str]):
        self.corpus.extend(new_docs)
        self.tokenize_corpus() 

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        if not self.bm25:
            print("BM25 index not initialized. Please load corpus first.")
            return []
        tokenized_query = self._tokenize(query)
        try:
            doc_scores = self.bm25.get_scores(tokenized_query)
            results = sorted(zip(self.corpus, doc_scores), key=lambda x: x[1], reverse=True)
            return results[:top_k]
        except Exception as e:
            print(f"BM25 search error: {e}")
            return []

    def load_from_pinecone(self):
        print("Loading BM25 corpus from Pinecone...")
        all_texts = []
        try:
            pc = Pinecone(api_key=PINECONE_API_KEY)
            self.pinecone_index = pc.Index(PINECONE_INDEX_NAME)

                                                                               
            embedding_dimension = SentenceTransformer(EMBEDDING_MODEL).get_embedding_dimension()
            
            response = self.pinecone_index.query(
                vector=[0.0] * embedding_dimension,
                top_k=10000,  
                include_metadata=True
            )
            
            for match in response.matches:
                if match.metadata and 'text' in match.metadata:
                    all_texts.append(match.metadata['text'])

            if not all_texts:
                print("No text found in Pinecone metadata.")
                return

            self.corpus = all_texts
            self.tokenize_corpus()
            print(f"BM25 index initialized with {len(self.corpus)} documents.")

        except Exception as e:
            print(f"Error loading BM25 corpus from Pinecone: {e}")
