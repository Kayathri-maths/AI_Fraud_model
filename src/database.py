import os

import psycopg2
from dotenv import load_dotenv

# Load environment variables from project root
load_dotenv()


def get_db_connection():
    try:
        connection = psycopg2.connect(
            host=os.getenv("DB_HOST"),
            port=os.getenv("DB_PORT"),
            database=os.getenv("DB_NAME"),
            user=os.getenv("DB_USER"),
            password=os.getenv("DB_PASSWORD"),
            sslmode=os.getenv("DB_SSLMODE", "require"),  # neon related
        )

        return connection

    except psycopg2.Error as error:
        print(f"Database connection error: {error}")
        raise
