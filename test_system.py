#!/usr/bin/env python3
"""
Test script for RAG ChatBot system
"""
import requests
import time
import json
import os
from pathlib import Path

# Configuration
BACKEND_URL = "http://localhost:8010"
EMBEDDING_URL = "http://localhost:8011"
GENERATION_URL = "http://localhost:8012"

def test_service_health():
    """Test if all services are running"""
    print("🔍 Testing service health...")
    
    services = [
        ("Backend", f"{BACKEND_URL}/health"),
        ("Embedding Service", f"{EMBEDDING_URL}/health"),
        ("Generation Service", f"{GENERATION_URL}/health"),
    ]
    
    all_healthy = True
    
    for name, url in services:
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                print(f"✅ {name}: Healthy")
            else:
                print(f"❌ {name}: Unhealthy (Status: {response.status_code})")
                all_healthy = False
        except Exception as e:
            print(f"❌ {name}: Not responding ({e})")
            all_healthy = False
    
    return all_healthy

def create_test_pdf():
    """Create a simple test PDF"""
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
        
        test_pdf_path = "test_document.pdf"
        c = canvas.Canvas(test_pdf_path, pagesize=letter)
        
        # Add some test content
        c.drawString(100, 750, "Test Document for RAG ChatBot")
        c.drawString(100, 700, "This is a sample document to test the RAG system.")
        c.drawString(100, 650, "It contains information about artificial intelligence and machine learning.")
        c.drawString(100, 600, "The document discusses various AI techniques including:")
        c.drawString(100, 550, "- Natural Language Processing")
        c.drawString(100, 500, "- Computer Vision")
        c.drawString(100, 450, "- Machine Learning Algorithms")
        c.drawString(100, 400, "- Deep Learning Networks")
        c.drawString(100, 350, "This content can be used to test question answering capabilities.")
        
        c.save()
        print(f"✅ Created test PDF: {test_pdf_path}")
        return test_pdf_path
        
    except ImportError:
        print("⚠️  reportlab not installed, creating a simple text file instead")
        test_txt_path = "test_document.txt"
        with open(test_txt_path, "w") as f:
            f.write("Test Document for RAG ChatBot\n")
            f.write("This is a sample document to test the RAG system.\n")
            f.write("It contains information about artificial intelligence and machine learning.\n")
            f.write("The document discusses various AI techniques including:\n")
            f.write("- Natural Language Processing\n")
            f.write("- Computer Vision\n")
            f.write("- Machine Learning Algorithms\n")
            f.write("- Deep Learning Networks\n")
            f.write("This content can be used to test question answering capabilities.\n")
        
        print(f"✅ Created test text file: {test_txt_path}")
        return test_txt_path

def test_document_upload():
    """Test document upload functionality"""
    print("\n📄 Testing document upload...")
    
    # Create test document
    test_file = create_test_pdf()
    
    try:
        with open(test_file, "rb") as f:
            files = {"file": (test_file, f, "application/pdf" if test_file.endswith('.pdf') else "text/plain")}
            response = requests.post(f"{BACKEND_URL}/upload-document", files=files, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Document uploaded successfully")
            print(f"   Document ID: {result['document_id']}")
            print(f"   Chunks processed: {result['chunks_processed']}")
            return result['document_id']
        else:
            print(f"❌ Document upload failed: {response.text}")
            return None
            
    except Exception as e:
        print(f"❌ Document upload error: {e}")
        return None
    finally:
        # Clean up test file
        if os.path.exists(test_file):
            os.remove(test_file)

def test_question_answering(document_id):
    """Test question answering functionality"""
    print("\n❓ Testing question answering...")
    
    test_questions = [
        "What is this document about?",
        "What AI techniques are mentioned?",
        "What is natural language processing?",
        "What are the main topics discussed?"
    ]
    
    for question in test_questions:
        print(f"\nQuestion: {question}")
        
        try:
            payload = {
                "question": question,
                "document_id": document_id
            }
            response = requests.post(f"{BACKEND_URL}/ask-question", json=payload, timeout=60)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ Answer: {result['answer'][:200]}...")
                if result.get('sources'):
                    print(f"   Sources: {len(result['sources'])} found")
            else:
                print(f"❌ Question failed: {response.text}")
                
        except Exception as e:
            print(f"❌ Question error: {e}")
        
        time.sleep(2)  # Wait between questions

def test_document_listing():
    """Test document listing functionality"""
    print("\n📋 Testing document listing...")
    
    try:
        response = requests.get(f"{BACKEND_URL}/documents", timeout=10)
        
        if response.status_code == 200:
            documents = response.json()
            print(f"✅ Found {len(documents)} documents")
            for doc in documents:
                print(f"   - {doc['filename']} ({doc['chunks_count']} chunks)")
        else:
            print(f"❌ Document listing failed: {response.text}")
            
    except Exception as e:
        print(f"❌ Document listing error: {e}")

def main():
    """Main test function"""
    print("🧪 RAG ChatBot System Test")
    print("=" * 50)
    
    # Test service health
    if not test_service_health():
        print("\n❌ Some services are not healthy. Please start all services first.")
        print("Run: python start_services.py")
        return
    
    # Test document upload
    document_id = test_document_upload()
    if not document_id:
        print("\n❌ Document upload failed. Cannot continue with tests.")
        return
    
    # Test document listing
    test_document_listing()
    
    # Test question answering
    test_question_answering(document_id)
    
    print("\n🎉 Test completed!")
    print("\nTo use the web interface, visit: http://localhost:8501")

if __name__ == "__main__":
    main()
