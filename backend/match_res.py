import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
import pinecone
from tqdm import tqdm


load_dotenv()
# -------------------------
# Config
# -------------------------
PINECONE_API_KEY = os.getenv("DB_API_KEY")
PINECONE_ENV = os.getenv("LLM_env")

# Pinecone setup
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "news-rag"

if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,
        dimension=384,   # MiniLM embeddings
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV)
    )

index = pc.Index(index_name)

# Embedding model
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# -------------------------
# IPL season URLs (squad/overview pages)
# -------------------------
season_urls = [
     "https://www.espncricinfo.com/series/ipl-2025-1449924/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2024-1410320/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2023-1345038/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2022-1298423/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/ipl-2021-1249214/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/ipl-2020-21-1210595/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/ipl-2019-1165643/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/ipl-2018-1131611/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/ipl-2017-1078425/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/ipl-2016-968923/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/pepsi-indian-premier-league-2015-791129/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/pepsi-indian-premier-league-2014-695871/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2013-586733/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2012-520932/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2011-466304/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2009-10-418064/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2009-374163/match-schedule-fixtures-and-results",
         "https://www.espncricinfo.com/series/indian-premier-league-2007-08-313494/match-schedule-fixtures-and-results"
]



HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def get_match_links(season_url):
    """Extract all match URLs from season page."""
    res = requests.get(season_url, headers=HEADERS)
    if res.status_code != 200:
        print(f"⚠️ Failed to load {season_url}")
        return []
    soup = BeautifulSoup(res.text, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a['href']
        if "/full-scorecard" in href:
            full_url = "https://www.espncricinfo.com" + href
            if full_url not in links:
                links.append(full_url)
    return links

def get_match_summary(match_url):
    """Extract match summary text from match page."""
    res = requests.get(match_url, headers=HEADERS)
    if res.status_code != 200:
        print(f"⚠️ Failed to load {match_url}")
        return ""
    soup = BeautifulSoup(res.text, "html.parser")
    summary_div = soup.find("div", class_="match-info")
    if summary_div:
        paragraphs = summary_div.find_all("p")
        text = " ".join(p.get_text() for p in paragraphs)
        return text.strip()
    return ""

def chunk_text(text, chunk_size=200):
    """Simple text chunking."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

# -------------------------
# Main Loop
# -------------------------

for season_url in season_urls:
    print(f"\n🌟 Processing season: {season_url}")
    match_links = get_match_links(season_url)
    print(f"Found {len(match_links)} matches")

    for match_url in tqdm(match_links, desc="Matches"):
        summary_text = get_match_summary(match_url)
        if not summary_text:
            continue
        chunks = chunk_text(summary_text, chunk_size=150)

        for i, chunk in enumerate(chunks):
            embedding = embed_model.encode(chunk).tolist()
            index.upsert([
                {
                    "id": f"{match_url.split('/')[-1]}_chunk{i}",
                    "values": embedding,
                    "metadata": {"source": match_url, "text": chunk}
                }
            ])

print("🎉 All IPL match summaries scraped and upserted to Pinecone!")
