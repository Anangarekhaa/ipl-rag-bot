import cohere
import os
from dotenv import load_dotenv
import mysql.connector

load_dotenv()

co = cohere.ClientV2(os.getenv("LLM_API_KEY"))


db_host = os.getenv("SQL_HOST")
db_user = os.getenv("SQL_USER")
db_password = os.getenv("SQL_PASSWORD")
db_name = os.getenv("SQL_DATABASE")

# Connect to MySQL
conn = mysql.connector.connect(
    host=db_host,
    user=db_user,
    password=db_password,
    database=db_name
)

cursor = conn.cursor(dictionary=True)




# Schema for LLM prompt

schema_description = """
Database IPLBot has these tables:

1. matches
- match_id (PK, int)
- match_number (int)
- season (year)
- date (date)
- team1_id (FK → teams.team_id)
- team2_id (FK → teams.team_id)
- venue (varchar)
- city (varchar)
- winner_team_id (FK → teams.team_id)
- player_of_match (varchar)
- toss_winner_id (FK → teams.team_id)
- toss_decision (varchar)
- result (varchar)
- eliminator (varchar)
- team1_players (text)
- team2_players (text)

2. players
- player_id (PK, int)
- name (varchar)

3. teams
- team_id (PK, int)
- name (varchar)
- coach (varchar)
- captain (varchar)

4. player_stats
- stat_id (PK, int)
- match_id (FK → matches.match_id)
- player_id (FK → players.player_id)
- runs_scored (int)
- balls_faced (int)
- fours (int)
- sixes (int)
- wickets (int)
- overs_bowled (decimal)
- runs_conceded (int)
- catches (int)

Guidelines:
- If user asks for highest/top/most, ORDER BY the relevant column DESC LIMIT 1
- If user asks for lowest/least, ORDER BY ASC LIMIT 1
- If user asks for “all” or “list”, do not use LIMIT
- Always return only the required columns, not SELECT *
"""


#  Function to convert NL → SQL

def nl_to_sql(user_question):
    prompt = f"""
You are a SQL assistant. The database has the following schema:

{schema_description}

Convert the following natural language query into a valid SQL SELECT statement.
Only return the SQL query. Use table/column names exactly as shown.

Query: "{user_question}"
"""
    response = co.chat(
    model="command-r",
    messages=[
        {
            "role": "system",
            "content": "You are an expert SQL assistant. Convert natural language questions into valid MySQL queries based on the schema provided."
        },
        {
            "role": "user",
            "content": prompt  # <- your prompt with schema + question
        }
    ],
    temperature=0.0  # keeps it deterministic and factual
)

    sql_query = response.message.content[0].text.strip()
    return sql_query


#  Function to run SQL

def run_sql(sql_query):
    try:
        cursor.execute(sql_query)
        return cursor.fetchall()
    except Exception as e:
        return f"SQL Error: {e}"


#  Function to convert SQL result → NL
def sql_to_nl(result):
    if not result:
        return "No results found."
    if isinstance(result, str):
        return result  # return SQL error message
    sentences = []
    for row in result:
        sentences.append(", ".join([f"{k}: {v}" for k,v in row.items()]))
    return " | ".join(sentences)


# 7️⃣ Chatbot Loop

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    # Convert NL → SQL
    sql_query = nl_to_sql(user_input)
    print(f"[DEBUG] SQL Query: {sql_query}")

    # Run SQL
    result = run_sql(sql_query)

    # Convert result → NL
    answer = sql_to_nl(result)
    print(f"Bot: {answer}")
