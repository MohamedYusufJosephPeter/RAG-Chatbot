#!/usr/bin/env python3
"""
Database setup script for RAG ChatBot
"""
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
import sys

def setup_database():
    """Setup PostgreSQL database with pgvector extension"""
    
    # Database configuration
    DB_CONFIG = {
        'host': 'localhost',
        'port': 5432,
        'user': 'postgres',
        'password': 'password',
        'database': 'rag_chatbot'
    }
    
    try:
        print("🔧 Setting up database...")
        
        # Connect to PostgreSQL
        conn = psycopg2.connect(
            host=DB_CONFIG['host'],
            port=DB_CONFIG['port'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password'],
            database='postgres'  # Connect to default database first
        )
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Create database if it doesn't exist
        print("Creating database...")
        cursor.execute(f"SELECT 1 FROM pg_database WHERE datname = '{DB_CONFIG['database']}'")
        if not cursor.fetchone():
            cursor.execute(f"CREATE DATABASE {DB_CONFIG['database']}")
            print(f"✅ Database '{DB_CONFIG['database']}' created")
        else:
            print(f"✅ Database '{DB_CONFIG['database']}' already exists")
        
        cursor.close()
        conn.close()
        
        # Connect to the new database
        conn = psycopg2.connect(**DB_CONFIG)
        conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
        cursor = conn.cursor()
        
        # Enable pgvector extension
        print("Enabling pgvector extension...")
        try:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
            print("✅ pgvector extension enabled")
        except Exception as e:
            print(f"⚠️  Warning: Could not enable pgvector extension: {e}")
            print("Please install pgvector extension manually")
        
        # Create tables
        print("Creating tables...")
        
        # Documents table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id VARCHAR PRIMARY KEY,
                filename VARCHAR NOT NULL,
                title VARCHAR,
                created_at VARCHAR
            )
        """)
        
        # Document chunks table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id VARCHAR PRIMARY KEY,
                document_id VARCHAR NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
        """)
        
        print("✅ Tables created successfully")
        
        cursor.close()
        conn.close()
        
        print("🎉 Database setup completed successfully!")
        print("\nNext steps:")
        print("1. Start Ollama: ollama serve")
        print("2. Pull Llama3 model: ollama pull llama3")
        print("3. Run the services: python start_services.py")
        
    except psycopg2.OperationalError as e:
        print(f"❌ Database connection error: {e}")
        print("\nPlease ensure PostgreSQL is running and accessible.")
        print("You can start PostgreSQL with Docker:")
        print("docker run --name postgres-rag -e POSTGRES_PASSWORD=password -e POSTGRES_DB=rag_chatbot -p 5432:5432 -d pgvector/pgvector:pg15")
        sys.exit(1)
    
    except Exception as e:
        print(f"❌ Error setting up database: {e}")
        sys.exit(1)

if __name__ == "__main__":
    setup_database()
