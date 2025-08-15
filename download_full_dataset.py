"""
Full Dataset Image Downloader
============================
Downloads all 25,000 images from the photos_url.csv file with improved error handling.

Features:
- Downloads all 25,000 images
- Better error handling and retry logic
- Progress tracking with resume capability
- Optimized for large datasets
- Memory efficient processing
"""

import pandas as pd
import requests
import os
from PIL import Image
from io import BytesIO
from tqdm import tqdm
import time
import json
from pathlib import Path

def download_full_dataset(output_dir="images", target_size=(800, 800), batch_size=50):
    """
    Download the complete dataset of 25,000 images
    
    Args:
        output_dir: Directory to save images (default: 'images')
        target_size: Max image dimensions (default: (800, 800))
        batch_size: Number of images to process in each batch
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load progress file if exists
    progress_file = f"{output_dir}_download_progress.json"
    downloaded_files = set()
    
    if os.path.exists(progress_file):
        with open(progress_file, 'r') as f:
            progress_data = json.load(f)
            downloaded_files = set(progress_data.get('downloaded_files', []))
        print(f"Resuming download from {len(downloaded_files)} already downloaded images")
    
    # Read CSV and prepare dataset
    print("Loading image URLs from photos_url.csv...")
    df = pd.read_csv("photos_url.csv")
    total_images = len(df)
    
    print(f"Total images to download: {total_images}")
    print(f"Already downloaded: {len(downloaded_files)}")
    print(f"Remaining: {total_images - len(downloaded_files)}")
    
    # Filter out already downloaded images
    remaining_images = []
    for idx, row in df.iterrows():
        filename = f"{(idx+1):05d}.jpg"
        if filename not in downloaded_files:
            remaining_images.append((idx, row))
    
    if not remaining_images:
        print("All images already downloaded!")
        return
    
    print(f"Starting download of {len(remaining_images)} remaining images...")
    
    # Download images in batches
    successful_downloads = len(downloaded_files)
    failed_downloads = 0
    
    for batch_start in range(0, len(remaining_images), batch_size):
        batch_end = min(batch_start + batch_size, len(remaining_images))
        batch = remaining_images[batch_start:batch_end]
        
        print(f"\nProcessing batch {batch_start//batch_size + 1}/{(len(remaining_images) + batch_size - 1)//batch_size}")
        
        for idx, row in tqdm(batch, desc=f"Batch {batch_start//batch_size + 1}"):
            try:
                # Download and save image
                filename = f"{(idx+1):05d}.jpg"
                output_path = os.path.join(output_dir, filename)
                
                # Skip if file already exists
                if os.path.exists(output_path):
                    successful_downloads += 1
                    downloaded_files.add(filename)
                    continue
                
                # Download with retry logic
                max_retries = 3
                for retry in range(max_retries):
                    try:
                        response = requests.get(row['photo_image_url'], timeout=30)
                        if response.status_code == 200:
                            img = Image.open(BytesIO(response.content))
                            if img.mode in ('RGBA', 'P'):
                                img = img.convert('RGB')
                            img.thumbnail(target_size, Image.Resampling.LANCZOS)
                            img.save(output_path, 'JPEG', quality=85, optimize=True)
                            
                            successful_downloads += 1
                            downloaded_files.add(filename)
                            
                            # Save progress periodically
                            if successful_downloads % 100 == 0:
                                save_progress(progress_file, downloaded_files, successful_downloads, failed_downloads)
                            
                            break  # Success, exit retry loop
                        else:
                            print(f"HTTP {response.status_code} for image {idx+1}")
                            if retry == max_retries - 1:
                                failed_downloads += 1
                    except Exception as e:
                        if retry == max_retries - 1:
                            print(f"Failed to download image {idx+1} after {max_retries} retries: {str(e)}")
                            failed_downloads += 1
                        else:
                            time.sleep(1)  # Wait before retry
                
                # Small delay to be respectful to the server
                time.sleep(0.05)
                
            except Exception as e:
                print(f"Error processing image {idx+1}: {str(e)}")
                failed_downloads += 1
                continue
        
        # Save progress after each batch
        save_progress(progress_file, downloaded_files, successful_downloads, failed_downloads)
        
        # Brief pause between batches
        time.sleep(1)
    
    # Final progress save
    save_progress(progress_file, downloaded_files, successful_downloads, failed_downloads)
    
    print(f"\n" + "="*50)
    print("DOWNLOAD COMPLETED!")
    print("="*50)
    print(f"✅ Successful downloads: {successful_downloads}")
    print(f"❌ Failed downloads: {failed_downloads}")
    print(f"📁 Images saved to: {output_dir}")
    print(f"📊 Success rate: {(successful_downloads/(successful_downloads+failed_downloads)*100):.1f}%")
    
    # Clean up progress file if all downloads successful
    if failed_downloads == 0:
        try:
            os.remove(progress_file)
            print("🧹 Progress file cleaned up")
        except:
            pass

def save_progress(progress_file, downloaded_files, successful_downloads, failed_downloads):
    """Save download progress to file"""
    progress_data = {
        'downloaded_files': list(downloaded_files),
        'successful_downloads': successful_downloads,
        'failed_downloads': failed_downloads,
        'timestamp': time.time()
    }
    
    with open(progress_file, 'w') as f:
        json.dump(progress_data, f, indent=2)

def check_download_status(output_dir="images"):
    """Check the status of downloaded images"""
    if not os.path.exists(output_dir):
        print(f"Directory {output_dir} does not exist")
        return
    
    image_files = [f for f in os.listdir(output_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    total_expected = 25000
    
    print(f"📊 Download Status:")
    print(f"   Expected images: {total_expected}")
    print(f"   Downloaded images: {len(image_files)}")
    print(f"   Missing images: {total_expected - len(image_files)}")
    print(f"   Completion: {(len(image_files)/total_expected*100):.1f}%")
    
    if len(image_files) > 0:
        # Check file sizes
        total_size = sum(os.path.getsize(os.path.join(output_dir, f)) for f in image_files)
        avg_size = total_size / len(image_files)
        print(f"   Total size: {total_size / (1024*1024):.1f} MB")
        print(f"   Average file size: {avg_size / 1024:.1f} KB")

if __name__ == "__main__":
    print("🚀 Starting Full Dataset Download")
    print("="*50)
    print("This will download all 25,000 images from the dataset.")
    print("Estimated time: 2-4 hours depending on your internet connection.")
    print("You can stop and resume the download at any time.")
    print("="*50)
    
    # Check current status
    check_download_status()
    
    # Start download
    download_full_dataset()
    
    # Final status check
    print("\n" + "="*50)
    print("FINAL STATUS:")
    check_download_status()
