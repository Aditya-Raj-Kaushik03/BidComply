"""Patch doc 69cc976d89c92352618fc1ce status back to 'completed'."""
from procedures.app_repositories.database import wait_for_db
from bson import ObjectId

db, col = wait_for_db(timeout_s=30)
if col is None:
    print("ERROR: MongoDB not connected")
else:
    result = col.update_one(
        {"_id": ObjectId("69cc976d89c92352618fc1ce")},
        {"$set": {"status": "completed"}},
    )
    print(f"Matched: {result.matched_count}, Modified: {result.modified_count}")
    doc = col.find_one(
        {"_id": ObjectId("69cc976d89c92352618fc1ce")},
        {"status": 1, "embeddingsStatus": 1}
    )
    print(f"Status now : {doc['status']}")
    print(f"Embeddings : {doc['embeddingsStatus']}")
