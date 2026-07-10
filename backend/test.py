import os
from dotenv import load_dotenv
import requests
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

                                                   
PINECONE_API_KEY = os.getenv("DB_API_KEY")
PINECONE_ENV = os.getenv("LLM_env")
BASE_URL = "https://en.wikipedia.org"

                     
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "news-rag"

if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV)
    )

index = pc.Index(index_name)

                 
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

                                                       
def fetch_wiki_content(title):
    """Fetch full Wikipedia page content in plain text with proper headers."""
    url = f"{BASE_URL}/w/api.php"
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": True,
        "titles": title,
        "format": "json"
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
    }
    try:
        response = requests.get(url, params=params, headers=headers)
        response.raise_for_status()
        data = response.json()
        page = next(iter(data['query']['pages'].values()))
        return page.get("extract", "")
    except Exception as e:
        print(f"Error fetching {title}: {e}")
        return ""


def upsert_to_pinecone(id, text, meta=None):
    """Embed text and upsert to Pinecone."""
    if not text:
        return
    vector = embed_model.encode(text).tolist()
    index.upsert([(id, vector, meta or {"text": text})])
    print(f"Inserted {id} into Pinecone.")

                                                  
def main():
    title = "Indian_Premier_League"
    content = fetch_wiki_content(title)
    
    if content:
        upsert_to_pinecone("IPL_general_info", content, {"url": f"{BASE_URL}/wiki/{title}"})
        print("General info added to Pinecone.\n")
    else:
        print("No general info found!")

if __name__ == "__main__":
    main()
