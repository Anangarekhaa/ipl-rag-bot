# import os
# import requests
# from bs4 import BeautifulSoup
# from sentence_transformers import SentenceTransformer
# from pinecone import Pinecone, ServerlessSpec
# from dotenv import load_dotenv
# import re

# load_dotenv()

# # Pinecone setup
# PINECONE_API_KEY = os.getenv("DB_API_KEY")
# PINECONE_ENV = os.getenv("LLM_env")
# pc = Pinecone(api_key=PINECONE_API_KEY)
# index_name = "news-rag"

# if index_name not in pc.list_indexes().names():
#     pc.create_index(
#         name=index_name,
#         dimension=384,
#         metric="cosine",
#         spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV)
#     )
# index = pc.Index(index_name)

# # Embedding model
# embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# BASE_URL = "https://en.wikipedia.org"
# CATEGORY_URL = "https://en.wikipedia.org/wiki/Category:Indian_Premier_League_cricketers"

# HEADERS = {"User-Agent": "Mozilla/5.0"}

# # Split text into smaller chunks for Pinecone metadata limit
# def chunk_text(text, max_words=300):
#     words = text.split()
#     for i in range(0, len(words), max_words):
#         yield " ".join(words[i:i+max_words])

# # Fetch page content
# def fetch_html(url):
#     try:
#         resp = requests.get(url, headers=HEADERS)
#         if resp.status_code == 200:
#             return resp.text
#     except Exception as e:
#         print(f"Failed to fetch {url}: {e}")
#     return None

# # Extract teams from main category page
# def get_team_links():
#     html = fetch_html(CATEGORY_URL)
#     if not html:
#         return []
#     soup = BeautifulSoup(html, "html.parser")
#     teams = []
#     for a in soup.select("#mw-subcategories a"):
#         link = a.get("href")
#         if link:
#             teams.append(BASE_URL + link)
#     return teams

# # Extract players from team page
# def get_player_links(team_url):
#     html = fetch_html(team_url)
#     if not html:
#         return []
#     soup = BeautifulSoup(html, "html.parser")
#     players = []
#     for a in soup.select("#mw-pages a"):
#         link = a.get("href")
#         if link:
#             players.append(BASE_URL + link)
#     return players

# # Extract full player info from player page
# def fetch_player_info(player_url):
#     html = fetch_html(player_url)
#     if not html:
#         return None
#     soup = BeautifulSoup(html, "html.parser")
#     info = {"url": player_url}

#     # Name
#     name_tag = soup.find("h1", {"id": "firstHeading"})
#     info["name"] = name_tag.text.strip() if name_tag else "Unknown"

#     # All paragraphs as summary
#     paragraphs = soup.select(".mw-parser-output > p")
#     full_text = " ".join([p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True)])
#     info["full_summary"] = full_text

#     # Infobox (DOB, nationality, role, batting, bowling, etc.)
#     infobox = soup.find("table", {"class": "infobox"})
#     if infobox:
#         for tr in infobox.find_all("tr"):
#             if tr.th and tr.td:
#                 key = tr.th.get_text(strip=True).lower().replace(" ", "_")
#                 value = tr.td.get_text(strip=True)
#                 info[key] = value

#     # Extract tables text (career stats, IPL stats)
#     tables = soup.find_all("table", {"class": "wikitable"})
#     for idx, table in enumerate(tables):
#         table_text = " ".join([cell.get_text(strip=True) for cell in table.find_all(["th","td"])])
#         info[f"table_{idx}"] = table_text
#         full_text += " " + table_text

#     # If Wikipedia page doesn't exist or says "does not exist", skip
#     if re.search(r"does not exist", full_text, re.I):
#         return None

#     info["full_text"] = full_text
#     return info

# # Upsert chunks to Pinecone
# def upsert_player(info):
#     if not info or "full_text" not in info:
#         return
#     for idx, chunk in enumerate(chunk_text(info["full_text"], max_words=300)):
#         vector = embed_model.encode(chunk).tolist()
#         id = f"{info['name'].replace(' ','_')}_{idx}"
#         metadata = {
#             "name": info["name"],
#             "url": info["url"],
#             "chunk_index": idx
#         }
#         index.upsert([(id, vector, metadata)])
#         print(f"Upserted chunk {idx} for {info['name']}")

# def main():
#     print("Fetching IPL teams...")
#     teams = get_team_links()
#     print(f"Found {len(teams)} teams.")

#     for team_url in teams:
#         print(f"\nProcessing team: {team_url}")
#         players = get_player_links(team_url)
#         print(f"Found {len(players)} players.")
#         for player_url in players:
#             print(f"Processing player: {player_url}")
#             info = fetch_player_info(player_url)
#             upsert_player(info)

# if __name__ == "__main__":
#     main()

import os
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
import re
import time

# Load environment variables
load_dotenv()
PINECONE_API_KEY = os.getenv("DB_API_KEY")
PINECONE_ENV = os.getenv("LLM_env")

# Pinecone setup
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

# Embedding model
embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Wikipedia category URL for RCB players
RCB_CATEGORY_URL = "https://en.wikipedia.org/wiki/Category:Royal_Challengers_Bengaluru_cricketers"

HEADERS = {"User-Agent": "Mozilla/5.0"}

def fetch_page(url):
    """Fetch HTML content of a page."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            return resp.text
    except Exception as e:
        print(f"Error fetching {url}: {e}")
    return None

def get_all_player_links(category_url):
    """Extract all player links by handling pagination."""
    player_urls = []
    next_page = category_url

    while next_page:
        print(f"Fetching category page: {next_page}")
        html = fetch_page(next_page)
        if not html:
            break
        soup = BeautifulSoup(html, "html.parser")

        # Extract player links
        links = soup.select(".mw-category-group a")
        for a in links:
            href = a.get("href")
            if href and href.startswith("/wiki/"):
                full_url = "https://en.wikipedia.org" + href
                player_urls.append(full_url)

        # Check if there's a next page link
        next_link = soup.find("a", text="next page")
        if next_link and "href" in next_link.attrs:
            next_page = "https://en.wikipedia.org" + next_link["href"]
            time.sleep(1)  # Be kind to Wikipedia servers
        else:
            next_page = None

    return player_urls

def clean_text(text):
    """Clean and normalize text."""
    return re.sub(r'\s+', ' ', text).strip()

def fetch_player_data(player_url):
    """Extract player's bio and infobox details from Wikipedia page."""
    html = fetch_page(player_url)
    if not html:
        return None
    
    soup = BeautifulSoup(html, "html.parser")
    
    # First paragraph summary
    first_para = soup.find("p")
    summary = clean_text(first_para.get_text()) if first_para else ""
    
    # Infobox extraction
    info = {"url": player_url}
    infobox = soup.find("table", {"class": "infobox"})
    if infobox:
        for tr in infobox.find_all("tr"):
            if tr.th and tr.td:
                key = clean_text(tr.th.get_text()).lower().replace(" ", "_")
                value = clean_text(tr.td.get_text())
                info[key] = value
    
    # Full summary text
    info["full_summary"] = f"name: {soup.find('h1').get_text()} | summary: {summary} | " + " | ".join([f"{k}: {v}" for k, v in info.items() if k not in ["full_summary", "url"]])
    info["name"] = soup.find("h1").get_text()
    return info

def safe_vector_id(name, suffix=""):
    """Ensure vector ID is ASCII only."""
    ascii_name = re.sub(r'[^A-Za-z0-9_]', '_', name)
    return f"{ascii_name}{suffix}"

def upsert_player(info):
    """Encode and upsert player info into Pinecone."""
    if not info:
        return
    # Truncate summary to avoid exceeding Pinecone metadata limit
    metadata_limit = 40000
    if len(info["full_summary"]) > metadata_limit:
        info["full_summary"] = info["full_summary"][:metadata_limit]
    
    vector = embed_model.encode(info["full_summary"]).tolist()
    vector_id = safe_vector_id(info["name"])
    index.upsert([(vector_id, vector, info)])
    print(f"Inserted {info['name']} into Pinecone.")

def main():
    print("Fetching RCB player list...")
    player_urls = get_all_player_links(RCB_CATEGORY_URL)
    print(f"Found {len(player_urls)} players.")
    
    for url in player_urls:
        print(f"Processing {url}")
        player_info = fetch_player_data(url)
        upsert_player(player_info)
        time.sleep(1)  # Be respectful to Wikipedia servers

if __name__ == "__main__":
    main()
