"""
FastAPI Backend for Image Search System
======================================
Production-ready API with web interface for visual search.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
import time
from image_search_system import ImageSearchSystem

# Initialize FastAPI app
app = FastAPI(
    title="Visual Search System API",
    description="Enterprise-grade image search with AI-powered explanations",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the search system
search_system = None

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class SearchResponse(BaseModel):
    query: str
    results: List[dict]
    search_time: float
    total_results: int

class SystemStats(BaseModel):
    total_images: int
    embedding_dimension: int
    model_name: str
    device: str
    images_directory: str

@app.on_event("startup")
async def startup_event():
    """Initialize the search system on startup"""
    global search_system
    print("Initializing Image Search System...")
    search_system = ImageSearchSystem()
    print("System initialized successfully!")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main web interface"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Visual Search System</title>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }
            
            .container {
                max-width: 1200px;
                margin: 0 auto;
                background: white;
                border-radius: 15px;
                box-shadow: 0 20px 40px rgba(0,0,0,0.1);
                overflow: hidden;
            }
            
            .header {
                background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                color: white;
                padding: 30px;
                text-align: center;
            }
            
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
            }
            
            .header p {
                font-size: 1.1em;
                opacity: 0.9;
            }
            
            .search-section {
                padding: 40px;
            }
            
            .search-box {
                display: flex;
                gap: 15px;
                margin-bottom: 30px;
            }
            
            .search-input {
                flex: 1;
                padding: 15px 20px;
                border: 2px solid #e1e5e9;
                border-radius: 10px;
                font-size: 16px;
                transition: border-color 0.3s;
            }
            
            .search-input:focus {
                outline: none;
                border-color: #4facfe;
            }
            
            .search-button {
                padding: 15px 30px;
                background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
                color: white;
                border: none;
                border-radius: 10px;
                font-size: 16px;
                cursor: pointer;
                transition: transform 0.2s;
            }
            
            .search-button:hover {
                transform: translateY(-2px);
            }
            
            .results-section {
                display: none;
            }
            
            .results-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 20px;
                margin-top: 20px;
            }
            
            .result-card {
                border: 1px solid #e1e5e9;
                border-radius: 10px;
                overflow: hidden;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            
            .result-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 10px 25px rgba(0,0,0,0.1);
            }
            
            .result-image {
                width: 100%;
                height: 200px;
                object-fit: cover;
            }
            
            .result-info {
                padding: 20px;
            }
            
            .result-rank {
                background: #4facfe;
                color: white;
                padding: 5px 10px;
                border-radius: 15px;
                font-size: 12px;
                display: inline-block;
                margin-bottom: 10px;
            }
            
            .result-score {
                color: #666;
                font-size: 14px;
                margin-bottom: 10px;
            }
            
            .result-explanation {
                color: #333;
                line-height: 1.5;
                font-size: 14px;
            }
            
            .loading {
                text-align: center;
                padding: 40px;
                color: #666;
            }
            
            .stats-section {
                background: #f8f9fa;
                padding: 20px;
                border-top: 1px solid #e1e5e9;
            }
            
            .stats-grid {
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 15px;
            }
            
            .stat-item {
                text-align: center;
                padding: 15px;
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 5px rgba(0,0,0,0.05);
            }
            
            .stat-value {
                font-size: 1.5em;
                font-weight: bold;
                color: #4facfe;
            }
            
            .stat-label {
                color: #666;
                font-size: 0.9em;
                margin-top: 5px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🔍 Visual Search System</h1>
                <p>AI-powered image search with intelligent explanations</p>
            </div>
            
            <div class="search-section">
                <div class="search-box">
                    <input type="text" id="searchInput" class="search-input" 
                           placeholder="Enter your search query (e.g., 'nature landscape', 'people working', 'modern building')">
                    <button onclick="searchImages()" class="search-button">Search</button>
                </div>
                
                <div id="loading" class="loading" style="display: none;">
                    <p>🔍 Searching images...</p>
                </div>
                
                <div id="results" class="results-section">
                    <h3>Search Results</h3>
                    <div id="resultsGrid" class="results-grid"></div>
                </div>
            </div>
            
            <div class="stats-section">
                <h3>System Statistics</h3>
                <div id="statsGrid" class="stats-grid"></div>
            </div>
        </div>
        
        <script>
            async function searchImages() {
                const query = document.getElementById('searchInput').value.trim();
                if (!query) {
                    alert('Please enter a search query');
                    return;
                }
                
                // Show loading
                document.getElementById('loading').style.display = 'block';
                document.getElementById('results').style.display = 'none';
                
                try {
                    const response = await fetch('/search', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            query: query,
                            top_k: 5
                        })
                    });
                    
                    const data = await response.json();
                    displayResults(data);
                } catch (error) {
                    console.error('Error:', error);
                    alert('Error performing search');
                } finally {
                    document.getElementById('loading').style.display = 'none';
                }
            }
            
            function displayResults(data) {
                const resultsGrid = document.getElementById('resultsGrid');
                resultsGrid.innerHTML = '';
                
                data.results.forEach(result => {
                    const card = document.createElement('div');
                    card.className = 'result-card';
                    card.innerHTML = `
                        <img src="/images/${result.filename}" alt="Search result" class="result-image">
                        <div class="result-info">
                            <div class="result-rank">Rank #${result.rank}</div>
                            <div class="result-score">Similarity: ${(result.similarity_score * 100).toFixed(1)}%</div>
                            <div class="result-explanation">${result.explanation}</div>
                        </div>
                    `;
                    resultsGrid.appendChild(card);
                });
                
                document.getElementById('results').style.display = 'block';
            }
            
            async function loadStats() {
                try {
                    const response = await fetch('/stats');
                    const stats = await response.json();
                    
                    const statsGrid = document.getElementById('statsGrid');
                    statsGrid.innerHTML = `
                        <div class="stat-item">
                            <div class="stat-value">${stats.total_images}</div>
                            <div class="stat-label">Total Images</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${stats.embedding_dimension}</div>
                            <div class="stat-label">Embedding Dimension</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${stats.device}</div>
                            <div class="stat-label">Device</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${stats.model_name.split('/').pop()}</div>
                            <div class="stat-label">Model</div>
                        </div>
                    `;
                } catch (error) {
                    console.error('Error loading stats:', error);
                }
            }
            
            // Load stats on page load
            loadStats();
            
            // Allow Enter key to trigger search
            document.getElementById('searchInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    searchImages();
                }
            });
        </script>
    </body>
    </html>
    """
    return html_content

# Mount static files for images
app.mount("/images", StaticFiles(directory="images"), name="images")

@app.post("/search", response_model=SearchResponse)
async def search_images(request: SearchRequest):
    """Search for images based on text query"""
    if not search_system:
        raise HTTPException(status_code=503, detail="Search system not initialized")
    
    try:
        start_time = time.time()
        results = search_system.search_images(request.query, request.top_k)
        search_time = time.time() - start_time
        
        return SearchResponse(
            query=request.query,
            results=results,
            search_time=search_time,
            total_results=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")

@app.get("/stats", response_model=SystemStats)
async def get_system_stats():
    """Get system statistics"""
    if not search_system:
        raise HTTPException(status_code=503, detail="Search system not initialized")
    
    return search_system.get_system_stats()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "system_initialized": search_system is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
