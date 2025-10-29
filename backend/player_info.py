# import os
# import mysql.connector
# import requests
# from bs4 import BeautifulSoup
# from sentence_transformers import SentenceTransformer
# from pinecone import Pinecone, ServerlessSpec
# from dotenv import load_dotenv

# load_dotenv()

# # Environment variables
# PINECONE_API_KEY = os.getenv("DB_API_KEY")
# PINECONE_ENV = os.getenv("LLM_env")

# # SQL setup
# conn = mysql.connector.connect(
#     host="localhost",
#     user="root",
#     password="rekha@123",
#     database="iplbot"
# )
# cursor = conn.cursor()

# # Pinecone setup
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

# # Wikipedia search URL
# WIKI_SEARCH = "https://en.wikipedia.org/w/index.php?search="

# def fetch_player_wiki(player_name):
#     headers = {"User-Agent": "Mozilla/5.0"}
#     search_url = WIKI_SEARCH + player_name.replace(" ", "+")
#     resp = requests.get(search_url, headers=headers)
#     if resp.status_code != 200:
#         return None

#     soup = BeautifulSoup(resp.text, "html.parser")

#     # First paragraph content
#     first_para = soup.find("p")
#     summary_text = first_para.get_text(strip=True) if first_para else ""

#     # Infobox
#     info = {"name": player_name, "summary": summary_text, "url": resp.url}
#     infobox = soup.find("table", {"class": "infobox vcard"})
#     if infobox:
#         for tr in infobox.find_all("tr"):
#             if tr.th and tr.td:
#                 key = tr.th.get_text(strip=True).lower().replace(" ", "_")
#                 value = tr.td.get_text(strip=True)
#                 info[key] = value

#     # Combine all into summary string
#     summary_items = [f"{k}: {v}" for k, v in info.items()]
#     info["full_summary"] = " | ".join(summary_items)
#     return info

# def upsert_player(info):
#     if not info:
#         return
#     vector = embed_model.encode(info["full_summary"]).tolist()
#     index.upsert([(info["name"], vector, info)])
#     print(f"Inserted {info['name']} into Pinecone.")

# def main():
#     cursor.execute("SELECT player_id, name FROM players")
#     players = cursor.fetchall()
#     for pid, name in players:
#         print(f"Processing {name}")
#         info = fetch_player_wiki(name)
#         if info:
#             upsert_player(info)
#         else:
#             print(f"Failed to fetch {name}")

# if __name__ == "__main__":
#     main()


import os
import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import mysql.connector
from dotenv import load_dotenv
import pandas as pd

# Load env variables
load_dotenv()
PINECONE_API_KEY = os.getenv("DB_API_KEY")
PINECONE_ENV = os.getenv("LLM_env")

# SQL setup
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="rekha@123",
    database="iplbot"
)
cursor = conn.cursor()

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

# Wikipedia search URL
WIKI_SEARCH = "https://en.wikipedia.org/w/index.php?search="

# Sections to extract
SECTIONS = [
    "Domestic career",
    "IPL career",
    "Indian Premier League",
    "International",
    "Awards and achievements",
    "Controversies",
    "Off-field",
]

def fetch_player_wiki(player_name):
    headers = {"User-Agent": "Mozilla/5.0"}
    search_url = WIKI_SEARCH + player_name.replace(" ", "+")
    resp = requests.get(search_url, headers=headers)
    if resp.status_code != 200:
        print(f"Failed to fetch {player_name}: {resp.status_code}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")
    info = {"name": player_name, "url": resp.url}

    # Extract infobox
    infobox = soup.find("table", {"class": "infobox vcard"})
    if infobox:
        for tr in infobox.find_all("tr"):
            if tr.th and tr.td:
                key = tr.th.get_text(strip=True).lower().replace(" ", "_")
                value = tr.td.get_text(strip=True)
                info[key] = value

    # Extract specific sections
    content = soup.find("div", {"class": "mw-parser-output"})
    section_texts = []
    current_heading = None
    for elem in content.find_all(["h2", "h3", "p", "ul", "ol"], recursive=False):
        if elem.name in ["h2", "h3"]:
            current_heading = elem.get_text().strip().lower()
        elif elem.name in ["p", "ul", "ol"] and current_heading:
            if any(section.lower() in current_heading for section in SECTIONS):
                text = elem.get_text(strip=True)
                if text:
                    section_texts.append(f"{current_heading}: {text}")

    # Extract career tables
    tables = content.find_all("table", {"class": "wikitable"})
    table_texts = []
    for table in tables:
        df = pd.read_html(str(table))[0]
        table_texts.append(df.to_string(index=False))

    # Combine everything
    full_summary = " | ".join([info.get("name", "")] + section_texts + table_texts)
    info["full_summary"] = full_summary
    return info

def upsert_player(info):
    if not info:
        return
    vector = embed_model.encode(info["full_summary"]).tolist()
    index.upsert([(info["name"], vector, info)])
    print(f"Inserted {info['name']} into Pinecone.")

def main(start_id=0):
    cursor.execute("SELECT player_id, name FROM players WHERE player_id >= %s ORDER BY player_id ASC", (start_id,))
    players = cursor.fetchall()
    for pid, name in players:
        print(f"Processing {pid}: {name}")
        info = fetch_player_wiki(name)
        if info:
            upsert_player(info)
        else:
            print(f"Failed to fetch {name}")

if __name__ == "__main__":
    main(start_id=0)  # Change start_id if resuming

