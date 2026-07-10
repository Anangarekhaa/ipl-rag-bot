import mysql.connector
from backend.config import SQL_HOST, SQL_USER, SQL_PASSWORD, SQL_DATABASE

class SQLTool:
    def __init__(self):
        self.connection = None

    def _get_connection(self):
        if not self.connection or not self.connection.is_connected():
            self.connection = mysql.connector.connect(
                host=SQL_HOST,
                user=SQL_USER,
                password=SQL_PASSWORD,
                database=SQL_DATABASE
            )
        return self.connection

    def execute_query(self, query: str) -> list:
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(query)
            if query.strip().upper().startswith(("SELECT", "SHOW", "DESCRIBE", "EXPLAIN")):
                result = cursor.fetchall()
            else:
                conn.commit()
                result = {"message": "Command executed successfully"}
            return result
        except mysql.connector.Error as err:
            print(f"SQL Error: {err}")
            return []
        finally:
            cursor.close()

    def get_table_schema(self, table_name: str) -> str:
        conn = self._get_connection()
        cursor = conn.cursor(dictionary=True)
        try:
            cursor.execute(f"DESCRIBE {table_name}")
            schema = []
            for column in cursor.fetchall():
                schema.append(f"{column['Field']} ({column['Type']})")
            return ", ".join(schema)
        except mysql.connector.Error as err:
            print(f"SQL Schema Error: {err}")
            return ""
        finally:
            cursor.close()
