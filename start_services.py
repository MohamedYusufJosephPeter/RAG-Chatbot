#!/usr/bin/env python3
"""
Script to start all RAG ChatBot services
"""
import subprocess
import time
import sys
import os
import signal
from pathlib import Path

def start_service(name, command, cwd=None):
    """Start a service in a subprocess"""
    print(f"Starting {name}...")
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return process
    except Exception as e:
        print(f"Error starting {name}: {e}")
        return None

def check_service_health(url, timeout=30):
    """Check if a service is healthy"""
    import requests
    try:
        response = requests.get(url, timeout=5)
        return response.status_code == 200
    except:
        return False

def main():
    """Main function to start all services"""
    print("🚀 Starting RAG ChatBot Services...")
    print("=" * 50)
    
    # Change to project directory
    project_dir = Path(__file__).parent
    os.chdir(project_dir)
    
    processes = []
    
    try:
        # Start Backend
        backend_process = start_service(
            "Backend",
            ["python", "main.py"],
            cwd="Backend"
        )
        if backend_process:
            processes.append(("Backend", backend_process))
        
        # Start Embedding Service
        embedding_process = start_service(
            "Embedding Service",
            ["python", "main.py"],
            cwd="EmbeddingService"
        )
        if embedding_process:
            processes.append(("Embedding Service", embedding_process))
        
        # Start Generation Service
        generation_process = start_service(
            "Generation Service",
            ["python", "main.py"],
            cwd="GenerationService"
        )
        if generation_process:
            processes.append(("Generation Service", generation_process))
        
        # Start Frontend
        frontend_process = start_service(
            "Frontend",
            ["streamlit", "run", "app.py"],
            cwd="Frontend"
        )
        if frontend_process:
            processes.append(("Frontend", frontend_process))
        
        print("\n⏳ Waiting for services to start...")
        time.sleep(10)
        
        # Check service health
        services = [
            ("Backend", "http://localhost:8010/health"),
            ("Embedding Service", "http://localhost:8011/health"),
            ("Generation Service", "http://localhost:8012/health"),
        ]
        
        print("\n🔍 Checking service health...")
        for name, url in services:
            if check_service_health(url):
                print(f"✅ {name} is healthy")
            else:
                print(f"❌ {name} is not responding")
        
        print("\n🌐 Services are starting up...")
        print("Frontend will be available at: http://localhost:8501")
        print("Backend API will be available at: http://localhost:8010")
        print("\nPress Ctrl+C to stop all services")
        
        # Keep running until interrupted
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\n🛑 Stopping all services...")
        
        for name, process in processes:
            print(f"Stopping {name}...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                print(f"Force killing {name}...")
                process.kill()
        
        print("✅ All services stopped")
        sys.exit(0)
    
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
