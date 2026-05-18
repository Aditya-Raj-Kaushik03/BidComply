import requests
import json
import os

BASE_URL = "http://127.0.0.1:8000"
API_KEY = "my-secret-test-key"
HEADERS = {"X-API-Key": API_KEY, "Content-Type": "application/json"}

def test_endpoint(method, path, data=None):
    url = f"{BASE_URL}{path}"
    try:
        if method == "GET":
            response = requests.get(url, headers=HEADERS)
        elif method == "POST":
            response = requests.post(url, headers=HEADERS, json=data)
        
        status = "WORKING" if response.status_code < 400 else "FAILED"
        print(f"[{status}] {method} {path} - Status: {response.status_code}")
        if response.status_code >= 400:
            print(f"  Error: {response.text}")
        return response.json() if "application/json" in response.headers.get("Content-Type", "") else response.text
    except Exception as e:
        print(f"[ERROR] {method} {path} - {str(e)}")
        return None

print("--- Testing API Endpoints ---")
test_endpoint("GET", "/")
test_endpoint("GET", "/documents/documents")
test_endpoint("POST", "/translation/translate", {"text": "Hello"})
test_endpoint("POST", "/compare/compare/syntactic", {"text1": "Hello world", "text2": "Hello world"})
test_endpoint("POST", "/compare/compare/semantic", {"text1": "Hello world", "text2": "Help world"})
test_endpoint("POST", "/compare/compare/metadata", {"vendor_meta": {"a": 1}, "rfp_meta": {"a": 1}})
test_endpoint("POST", "/compare/compare/certificates", {"vendor_certs": ["ISO 27001"], "required_certs": ["ISO 27001"]})
