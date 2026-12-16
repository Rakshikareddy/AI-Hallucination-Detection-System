
import sqlite3


def get_connection():
    return sqlite3.connect("evaluations.db")


def create_table():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS evaluations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT NOT NULL,
            ai_response TEXT NOT NULL,
            reference_answer TEXT,
            source_document TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_evaluation(data):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO evaluations
        (question, ai_response, reference_answer, source_document)
        VALUES (?, ?, ?, ?)
    """, (
        data.question,
        data.ai_response,
        data.reference_answer,
        data.source_document
    ))

    evaluation_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return evaluation_id
