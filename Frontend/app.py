import streamlit as st
import requests
import json
import time
from typing import List, Dict
import os

# Configure page
st.set_page_config(
    page_title="RAG ChatBot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
BACKEND_URL = "http://localhost:8010"
EMBEDDING_URL = "http://localhost:8011"
GENERATION_URL = "http://localhost:8012"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "current_document" not in st.session_state:
    st.session_state.current_document = None
if "documents" not in st.session_state:
    st.session_state.documents = []

def check_service_health():
    """Check if all services are running"""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            return health_data
        return None
    except:
        return None

def load_documents():
    """Load list of documents"""
    try:
        response = requests.get(f"{BACKEND_URL}/documents", timeout=10)
        if response.status_code == 200:
            return response.json()
        return []
    except:
        return []

def upload_document(file):
    """Upload document to backend"""
    try:
        files = {"file": (file.name, file.getvalue(), "application/pdf")}
        response = requests.post(f"{BACKEND_URL}/upload-document", files=files, timeout=300)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error uploading document: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error uploading document: {str(e)}")
        return None

def ask_question(question: str, document_id: str = None):
    """Ask a question to the RAG system"""
    try:
        payload = {
            "question": question,
            "document_id": document_id
        }
        response = requests.post(f"{BACKEND_URL}/ask-question", json=payload, timeout=60)
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error asking question: {response.text}")
            return None
    except Exception as e:
        st.error(f"Error asking question: {str(e)}")
        return None

def delete_document(document_id: str):
    """Delete a document from the system"""
    try:
        response = requests.delete(f"{EMBEDDING_URL}/documents/{document_id}", timeout=30)
        
        if response.status_code == 200:
            return True
        else:
            st.error(f"Error deleting document: {response.text}")
            return False
    except Exception as e:
        st.error(f"Error deleting document: {str(e)}")
        return False

def main():
    st.title("🤖 RAG ChatBot")
    st.markdown("Upload a PDF document and ask questions about its content using Retrieval-Augmented Generation (RAG)")
    
    # Sidebar for document management
    with st.sidebar:
        st.header("📄 Document Management")
        
        # Health check
        health = check_service_health()
        if health:
            st.success("✅ All services are running")
            if "services" in health:
                for service, status in health["services"].items():
                    if "unhealthy" in status:
                        st.error(f"❌ {service}: {status}")
                    else:
                        st.success(f"✅ {service}: {status}")
        else:
            st.error("❌ Services are not running. Please start the backend services.")
            st.stop()
        
        # Document upload
        st.subheader("Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Upload a PDF document to ask questions about"
        )
        
        if uploaded_file is not None:
            if st.button("Upload Document", type="primary"):
                with st.spinner("Processing document..."):
                    result = upload_document(uploaded_file)
                    if result:
                        st.success(f"✅ Document uploaded successfully!")
                        st.info(f"Document ID: {result['document_id']}")
                        st.info(f"Chunks processed: {result['chunks_processed']}")
                        st.session_state.current_document = result['document_id']
                        st.session_state.documents = load_documents()
                        st.rerun()
        
        # Document selection
        st.subheader("Select Document")
        documents = load_documents()
        
        if documents:
            document_options = {f"{doc['filename']} ({doc['chunks_count']} chunks)": doc['id'] for doc in documents}
            selected_doc = st.selectbox(
                "Choose a document to chat with:",
                options=list(document_options.keys()),
                index=0 if not st.session_state.current_document else None
            )
            
            if selected_doc:
                st.session_state.current_document = document_options[selected_doc]
                st.success(f"Selected: {selected_doc}")
            
            # Document management section
            st.subheader("Document Management")
            
            # Show current document info
            if st.session_state.current_document:
                current_doc = next((doc for doc in documents if doc['id'] == st.session_state.current_document), None)
                if current_doc:
                    st.info(f"**Current:** {current_doc['filename']}")
                    st.info(f"**Chunks:** {current_doc['chunks_count']}")
            
            # Delete document section
            st.markdown("**Delete Document**")
            delete_options = {f"{doc['filename']} ({doc['chunks_count']} chunks)": doc['id'] for doc in documents}
            doc_to_delete = st.selectbox(
                "Select document to delete:",
                options=[""] + list(delete_options.keys()),
                key="delete_selectbox"
            )
            
            if doc_to_delete and st.button("🗑️ Delete Document", type="secondary"):
                if delete_document(delete_options[doc_to_delete]):
                    st.success(f"✅ Document '{doc_to_delete}' deleted successfully!")
                    
                    # If we deleted the currently active document, clear it
                    if st.session_state.current_document == delete_options[doc_to_delete]:
                        st.session_state.current_document = None
                        st.info("ℹ️ Current document was deleted. Please select a new document.")
                    
                    # Refresh document list
                    st.session_state.documents = load_documents()
                    st.rerun()
                else:
                    st.error("❌ Failed to delete document. Please try again.")
        else:
            st.info("No documents uploaded yet. Upload a PDF to get started.")
    
    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.header("💬 Chat")
        
        # Display chat messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources if available
                if "sources" in message and message["sources"]:
                    with st.expander("📚 Sources"):
                        for i, source in enumerate(message["sources"], 1):
                            st.text(f"Source {i}: {source}")
    
    with col2:
        st.header("ℹ️ Info")
        
        if st.session_state.current_document:
            st.success("✅ Document loaded")
        else:
            st.warning("⚠️ No document selected")
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.messages = []
            st.rerun()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about the document..."):
        if not st.session_state.current_document:
            st.warning("Please upload and select a document first.")
        else:
            # Add user message to chat
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = ask_question(prompt, st.session_state.current_document)
                    
                    if response:
                        # Display assistant response
                        st.markdown(response["answer"])
                        
                        # Show sources if available
                        if response.get("sources"):
                            with st.expander("📚 Sources"):
                                for i, source in enumerate(response["sources"], 1):
                                    st.text(f"Source {i}: {source}")
                        
                        # Add assistant message to chat
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": response["answer"],
                            "sources": response.get("sources", [])
                        })
                    else:
                        st.error("Failed to get response. Please try again.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>RAG ChatBot powered by Streamlit, FastAPI, PostgreSQL, and Ollama</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
