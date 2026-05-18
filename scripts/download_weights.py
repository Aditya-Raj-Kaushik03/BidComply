import os
import urllib.request
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_yolo_weights():
    os.makedirs("weights", exist_ok=True)
    weights_path = os.path.join("weights", "yolov8n.pt")
    
    if os.path.exists(weights_path):
        logger.info(f"Weights already exist at {weights_path}")
        return

    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
    logger.info(f"Downloading YOLOv8 weights from {url}...")
    
    try:
        urllib.request.urlretrieve(url, weights_path)
        logger.info(f"Successfully downloaded weights to {weights_path}")
    except Exception as e:
        logger.error(f"Failed to download weights: {e}")

if __name__ == "__main__":
    download_yolo_weights()
