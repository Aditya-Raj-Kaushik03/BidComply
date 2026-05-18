import json
import os
import sys
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest

# Add project root to path if needed to find config
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from procedures.app_config import config

def analyze_document_azure(file_path, output_json="analysis_results.json"):
    """
    Utility to analyze documents using Azure Document Intelligence.
    """
    endpoint = config.AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT
    key = config.AZURE_DOCUMENT_INTELLIGENCE_KEY
    
    if not endpoint or not key:
        print("Error: Azure Document Intelligence credentials not found in config.")
        return

    client = DocumentIntelligenceClient(
        endpoint=endpoint, 
        credential=AzureKeyCredential(key)
    )

    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    print(f"Processing: {os.path.basename(file_path)}...")

    with open(file_path, "rb") as f:
        poller = client.begin_analyze_document(
            "prebuilt-read", 
            AnalyzeDocumentRequest(bytes_source=f.read())
        )
    
    result = poller.result()

    clean_data = {
        "filename": os.path.basename(file_path),
        "content": result.content
    }

    # Save to JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(clean_data, f, indent=4, ensure_ascii=False)

    print(f"Success! Clean JSON saved to '{output_json}'")

if __name__ == "__main__":
    # Example usage
    test_file = "C:/Users/adity/Downloads/Azure Document/response.pdf"
    analyze_document_azure(test_file)
