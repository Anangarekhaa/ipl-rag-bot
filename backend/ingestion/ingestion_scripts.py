

import pandas as pd
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, Index
import hashlib
import os

from backend.config import PINECONE_API_KEY, PINECONE_INDEX_NAME, EMBEDDING_MODEL


                                       
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    raise ValueError("PINECONE_API_KEY not found in environment variables.")

pinecone = Pinecone(api_key=PINECONE_API_KEY)
index = pinecone.Index(PINECONE_INDEX_NAME)
model = SentenceTransformer(EMBEDDING_MODEL)


def generate_unique_id(text: str) -> str:
    """Generates a unique ID from text using SHA-256."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def ingest_wikipedia_data(pages: list[str]):
    """Ingests data from Wikipedia pages into Pinecone."""
    print(f"Ingesting data from Wikipedia pages: {pages}")
    all_documents = []
    for page_title in pages:
        try:
            page = wikipedia.page(page_title, auto_suggest=False)
            content = page.content
                                                           
                                                                                           
            sentences = re.split(r'(?<=[.!?])\s+', content)
            
            for sentence in sentences:
                if sentence and len(sentence.split()) > 10:                                     
                    doc_id = generate_unique_id(sentence)
                    embedding = model.encode(sentence).tolist()
                    all_documents.append(
                        (doc_id, embedding, {"text": sentence, "source": "wikipedia", "title": page_title})
                    )
        except wikipedia.exceptions.PageError:
            print(f"Wikipedia page not found: {page_title}")
        except Exception as e:
            print(f"Error ingesting Wikipedia page {page_title}: {e}")

    if all_documents:
        try:
            index.upsert(vectors=all_documents, namespace="ipl_rag")
            print(f"Upserted {len(all_documents)} documents from Wikipedia.")
        except Exception as e:
            print(f"Error during Pinecone upsert for Wikipedia data: {e}")


def ingest_ipl_csv_data(filepath: str):
    """Ingests data from IPL CSV files into Pinecone."""
    print(f"Ingesting data from CSV file: {filepath}")
    try:
        df = pd.read_csv(filepath)
        all_documents = []

                                                                  
        if 'matches' in filepath.lower():
            df['match_summary'] = df.apply(lambda row: f"Match {row['match_id']} in season {row['season']} between {row['team1']} and {row['team2']} was won by {row['winner_team']}. Played at {row['venue']} on {row['date']}.", axis=1)
            for index, row in df.iterrows():
                summary = row['match_summary']
                doc_id = generate_unique_id(summary)
                embedding = model.encode(summary).tolist()
                all_documents.append(
                    (doc_id, embedding, {"text": summary, "source": "csv_matches", "match_id": row['match_id']})
                )
                                                                                             
            
        if all_documents:
            index.upsert(vectors=all_documents, namespace="ipl_rag")
            print(f"Upserted {len(all_documents)} documents from {filepath}.")

    except FileNotFoundError:
        print(f"CSV file not found: {filepath}")
    except Exception as e:
        print(f"Error ingesting CSV data from {filepath}: {e}")


                                                                     
def combine_ingestion():
    print("Starting combined data ingestion...")                                                
                                                              
    print("Combined data ingestion finished.")

if __name__ == "__main__":
                                                                                                                 
    print("Running ingestion scripts...")                                                  
    pass
