import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

                    
PINECONE_API_KEY = os.getenv("DB_API_KEY")
PINECONE_ENV = os.getenv("LLM_env")                        

                            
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

                        
BASE_URL = "https://en.wikipedia.org"
IPL_PAGE = f"{BASE_URL}/wiki/Indian_Premier_League"

def fetch_page(url):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        resp = requests.get(url, headers=headers)
        if resp.status_code == 200:
            return resp.text
        else:
            print(f"Failed to fetch {url}: {resp.status_code}")
    except Exception as e:
        print(f"Error fetching {url}: {e}")
    return None

def extract_season_urls(html):
    soup = BeautifulSoup(html, "html.parser")
    urls = set()
    for a_tag in soup.find_all("a", href=True):
        href = a_tag["href"]
        if "Indian_Premier_League" in href and not href.startswith("#") and any(str(y) in href for y in range(2008, 2026)):
            urls.add(BASE_URL + href)
    return sorted(urls)

def extract_summary(url):
    html = fetch_page(url)
    if not html:
        return None
    soup = BeautifulSoup(html, "html.parser")
    paragraphs = soup.find_all("p")
    summary = " ".join(p.get_text(strip=True) for p in paragraphs[:5])                      
    return summary.strip()

def upsert_to_pinecone(url, summary):
    if not summary:
        return
    vector = embed_model.encode(summary).tolist()
    id = url.split("/")[-1]
    index.upsert([(id, vector, {"url": url, "text": summary})])
    print(f"Inserted {url} into Pinecone.")

def main():
    html = fetch_page(IPL_PAGE)
    if not html:
        return
    
    season_urls = extract_season_urls(html)
    if not season_urls:
        print("No season URLs found!")
        return
    
    print(f"Found {len(season_urls)} season URLs. Processing...")
    for url in season_urls:
        print(f"Processing {url}")
        summary = extract_summary(url)
        if summary:
            upsert_to_pinecone(url, summary)
        else:
            print(f"No summary found for {url}")

if __name__ == "__main__":
    main()

