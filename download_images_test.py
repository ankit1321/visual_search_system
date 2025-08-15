"""
Image Downloader for Photo Dataset - Test Version
--------------------------------
This script downloads a smaller subset of images for testing the system.

Usage:
    python download_images_test.py
"""

import pandas as pd
import requests
import os
from PIL import Image
from io import BytesIO
from tqdm import tqdm
import time

def download_images_test(num_images=100, output_dir="images_test", target_size=(800, 800)):
    """
    Download a subset of images for testing
    
    Args:
        num_images: Number of images to download (default: 100 for testing)
        output_dir: Directory to save images (default: 'images_test')
        target_size: Max image dimensions (default: (800, 800))
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Read CSV and prepare dataset
    df = pd.read_csv("photos_url.csv")
    df = df.head(num_images)  # Only download first 100 images for testing
    
    print(f"Downloading {len(df)} images to {output_dir}...")
    
    successful_downloads = 0
    failed_downloads = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # Download and save image
            filename = f"{(idx+1):04d}.jpg"
            output_path = os.path.join(output_dir, filename)
            
            # Skip if file already exists
            if os.path.exists(output_path):
                successful_downloads += 1
                continue
            
            response = requests.get(row['photo_image_url'], timeout=15)
            if response.status_code == 200:
                img = Image.open(BytesIO(response.content))
                if img.mode in ('RGBA', 'P'):
                    img = img.convert('RGB')
                img.thumbnail(target_size, Image.Resampling.LANCZOS)
                img.save(output_path, 'JPEG', quality=85, optimize=True)
                successful_downloads += 1
                
                # Small delay to be respectful to the server
                time.sleep(0.1)
                
            else:
                print(f"Failed to download image {idx+1}: HTTP {response.status_code}")
                failed_downloads += 1
                
        except Exception as e:
            print(f"Error downloading image {idx+1}: {str(e)}")
            failed_downloads += 1
            continue
    
    print(f"\nDownload completed!")
    print(f"Successful: {successful_downloads}")
    print(f"Failed: {failed_downloads}")
    print(f"Images saved to: {output_dir}")

if __name__ == "__main__":
    # Download 100 images for testing
    download_images_test(num_images=100)
