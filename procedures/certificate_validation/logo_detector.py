import cv2
import numpy as np
import os
import json

# Default thresholds used when no config.json entry exists for a logo
DEFAULT_MIN_MATCHES = 10
DEFAULT_MAX_DISTANCE = 50

def load_logo_config(template_dir="templates"):
    """
    Loads per-logo ORB thresholds from templates/config.json.
    Returns a dict keyed by logo filename stem (without extension).
    """
    config_path = os.path.join(template_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return {}

def detect_logo(image_path, template_dir="templates"):
    """
    Detects if any logos from the template_dir are present in the image.
    Uses ORB feature matching with per-logo configurable thresholds.
    """
    if not os.path.exists(image_path):
        return {"detected": False, "error": "Image file not found"}

    img = cv2.imread(image_path)
    if img is None:
        return {"detected": False, "error": "Could not read image"}

    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Initialize ORB detector
    orb = cv2.ORB_create(nfeatures=1000)
    kp1, des1 = orb.detectAndCompute(img_gray, None)

    if des1 is None:
        return {"detected": False, "error": "No features found in certificate image"}

    # BFMatcher with Hamming distance for ORB
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # Load per-logo config
    logo_config = load_logo_config(template_dir)

    results = []

    if not os.path.exists(template_dir):
        return {"detected": False, "error": f"Template directory '{template_dir}' not found"}

    for template_name in os.listdir(template_dir):
        if not template_name.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        # Look up thresholds for this specific logo
        stem = os.path.splitext(template_name)[0]
        logo_cfg = logo_config.get(stem, {})
        min_matches = logo_cfg.get("min_matches", DEFAULT_MIN_MATCHES)
        max_distance = logo_cfg.get("max_distance", DEFAULT_MAX_DISTANCE)

        template_path = os.path.join(template_dir, template_name)
        template = cv2.imread(template_path, 0)
        if template is None:
            continue

        kp2, des2 = orb.detectAndCompute(template, None)
        if des2 is None:
            continue

        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        # Apply per-logo distance threshold
        good_matches = [m for m in matches if m.distance < max_distance]

        # Confidence: proportion of template keypoints matched
        confidence = len(good_matches) / max(len(kp2), 1)

        if len(good_matches) >= min_matches:
            results.append({
                "logo_name": template_name,
                "confidence": float(round(confidence, 3)),
                "match_count": len(good_matches),
                "is_iso": "iso" in template_name.lower(),
                "thresholds_used": {"min_matches": min_matches, "max_distance": max_distance}
            })

    if results:
        best_match = max(results, key=lambda x: x['match_count'])
        return {
            "detected": True,
            "best_match": best_match,
            "all_matches": results
        }

    return {"detected": False, "message": "No logos detected"}

import logging
logger = logging.getLogger(__name__)

def calibrate(image_path):
    """
    Runs ORB calibration on a known-good certificate image to retrieve threshold recommendations.
    Results are written to server logs.
    """
    if not os.path.exists(image_path):
        logger.error(f"Calibration failed: image {image_path} not found")
        return

    img = cv2.imread(image_path, 0)
    if img is None:
        logger.error(f"Calibration failed: could not read {image_path}")
        return

    orb = cv2.ORB_create(nfeatures=1000)
    kp, des = orb.detectAndCompute(img, None)

    if des is None:
        logger.info(f"Calibration for {os.path.basename(image_path)}: No keypoints found.")
        return

    num_keypoints = len(kp)
    filename = os.path.basename(image_path)
    
    # A simple heuristic for min_matches is 5% of keypoints, clamped between 10 and 50
    recommended_min_matches = max(10, min(50, int(num_keypoints * 0.05)))
    recommended_distance_threshold = 50

    logger.info(f"Running ORB calibration for {filename}")
    logger.info(f"Found {num_keypoints} keypoints in the calibration image.")
    logger.info(f"Recommended min_matches threshold: {recommended_min_matches}")
    logger.info(f"Recommended distance threshold: {recommended_distance_threshold}")

if __name__ == "__main__":
    print("Logo detection module loaded.")
