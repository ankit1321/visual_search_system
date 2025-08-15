"""
Test script for the Visual Search System API
"""

import requests
import json
import time

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:8000"
    
    print("🧪 Testing Visual Search System API")
    print("=" * 50)
    
    # Test health endpoint
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            print("✅ Health check passed")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return
    
    # Test stats endpoint
    print("\n2. Testing stats endpoint...")
    try:
        response = requests.get(f"{base_url}/stats")
        if response.status_code == 200:
            stats = response.json()
            print("✅ Stats retrieved successfully")
            print(f"   Total images: {stats['total_images']}")
            print(f"   Embedding dimension: {stats['embedding_dimension']}")
            print(f"   Model: {stats['model_name']}")
            print(f"   Device: {stats['device']}")
        else:
            print(f"❌ Stats failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Stats error: {e}")
    
    # Test search endpoint
    test_queries = [
        "nature landscape",
        "people working",
        "modern building",
        "delicious food",
        "cute animals"
    ]
    
    print("\n3. Testing search functionality...")
    for i, query in enumerate(test_queries, 1):
        print(f"\n   Test {i}: Searching for '{query}'")
        try:
            start_time = time.time()
            response = requests.post(f"{base_url}/search", json={
                "query": query,
                "top_k": 3
            })
            search_time = time.time() - start_time
            
            if response.status_code == 200:
                results = response.json()
                print(f"   ✅ Search completed in {search_time:.3f}s")
                print(f"   📊 Found {results['total_results']} results")
                print(f"   🎯 Top result: {results['results'][0]['filename']} (Score: {results['results'][0]['similarity_score']:.3f})")
                print(f"   💡 Explanation: {results['results'][0]['explanation'][:80]}...")
            else:
                print(f"   ❌ Search failed: {response.status_code}")
        except Exception as e:
            print(f"   ❌ Search error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 API testing completed!")
    print("\n🌐 Web interface available at: http://localhost:8000")
    print("📚 API documentation at: http://localhost:8000/docs")

if __name__ == "__main__":
    test_api()
