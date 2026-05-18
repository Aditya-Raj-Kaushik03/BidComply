# BidComply Backend System

Welcome to the BidComply Backend! 

BidComply takes massive, complex documents (like RFPs and vendor proposals) and automatically figures out if they match. Behind the scenes, it reads the text, translates it to English, spots hidden plagiarism, checks for forged metadata, and gives you a single compliance score.

---

## 🚀 1. Setup & Installation

### Step A: Start your Virtual Environment
First, you need to step inside the Python bubble so you don't mess up your computer's main settings.
```bash
# On Windows
.venv\Scripts\activate

# On Mac/Linux
source .venv/bin/activate
```

### Step B: Install the Requirements
Now, grab all the AI tools, web packages, and database connections the app needs to run.
```bash
pip install -r requirements.txt
```

### Step C: Run the App
Finally, spin up the development server. It will auto-reload if you change any code.
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Once you see **"Application startup complete"**, pop open your browser and go to `http://localhost:8000/docs`. That's where you can interact with the system visually!

---

## 📖 2. How to Use the API (The Endpoints)

Here is a simple, no-nonsense guide on how to use every endpoint and exactly when you need them.

> **🔒 Note on Security**: Every endpoint needs an API key to work. In the Swagger UI at `http://localhost:8000/docs`, click the **Authorize** button in the top right and paste in your `BIDCOMPLY_API_KEY`.

---

### 📥 A. Data Upload
*You always start here. The system can't check a document until it's uploaded.*

#### **`POST /data/upload`**  
* **When to use**: Do this the exact moment you receive a brand new RFP document or a new vendor proposal.  
* **How it looks going in**:
  * `file`: `[Select your .pdf or .docx file]`
  * `rfp_id`: `settlemintIndia2026`
  * `vendor_id`: `meta123`
* **What you get back**:
  ```json
  {
    "status": "success",
    "data": { "docId": "6118434f-66ba-40ee-93d0-9bdb0e339a0a" },
    "message": "File uploaded and background extraction started"
  }
  ```

---

### ⏱️ B. Checking on Your Documents
*Reading 100 pages of text takes a little time. Use these to check if the app is done reading.*

#### **`GET /documents/documents/{doc_id}/status`**  
* **When to use**: Use this right after uploading to see if it's done pulling out all the text and images.  
* **How it looks going in (URL)**:
  * `doc_id`: `6118434f...`
* **What you get back**:
  ```json
  {
    "status": "success",
    "data": { "status": "completed", "progress": "100%" },
    "message": "Document is ready for comparison."
  }
  ```

#### **`GET /documents/documents`**  
* **When to use**: Use this if you forgot a file's ID and just want to browse everything currently saved in your database.
* **How it looks going in**:
  * `rfp_id`: `settlemintIndia2026` (optional filter)
* **What you get back**:
  ```json
  {
    "status": "success",
    "data": {
      "documents": [
        { "vendorId": "meta123", "status": "completed", "docId": "..." }
      ]
    }
  }
  ```

---

### 🧠 C. The Core Audit (Checking for Bullshit)
*These endpoints do the actual heavy lifting to tell you if the vendor is compliant.*

#### **`POST /compare/compare/vendors`**  
* **When to use**: **This is the main event.** Once your RFP and Vendor docs both say "completed", use this to get your final Pass/Fail grade.  
* **How it looks going in**:
  ```json
  {
    "rfp_id": "settlemintIndia2026",
    "vendor_a": "meta456",
    "vendor_b": "meta123"
  }
  ```
* **What you get back**:
  ```json
  {
    "status": "success",
    "data": {
      "rfp_id": "settlemintIndia2026",
      "similarity_score": 0.8954,
      "risk_level": "LOW",
      "metadata_mismatches": ["No forgery detected. Safely compliant."]
    }
  }
  ```

#### **`POST /difference/compare`**  
* **When to use**: Use this if you suspect a vendor completely copy-pasted a competitor's ideas. It mathematically checks for plagiarism.  
* **How it looks going in**:
  * Upload the source file.
  * Upload the suspicious vendor file.
* **What you get back**:
  ```json
  {
    "status": "success",
    "data": {
      "flagged_passages": [
        "Identical snippet found on Page 4: 'Blockchain deployment phases...'"
      ]
    }
  }
  ```

---

### 🔬 D. Deep Diagnostics (Under the Hood)
*These are smaller tools used to check very specific parts of a proposal instead of parsing the whole thing.*

* **`POST /compare/compare/metadata`**  
  * **When to use**: Use this if you suspect a vendor maliciously lied about when they created the document.
* **`POST /compare/compare/certificates`**  
  * **When to use**: Use this to quickly verify if the vendor actually has the ISO standard you asked for (e.g., ISO 27001).  
* **`POST /compare/compare/syntactic`**  
  * **When to use**: Use this to test if two sentences are spelled exactly the same way.  
* **`POST /compare/compare/semantic`**  
  * **When to use**: Use this to ask the AI if two sentences *mean the same thing*, even if they use entirely different words. 

---

### 🌍 E. External Help Tools

* **`POST /translation/translate`**  
  * **When to use**: Use this if you just need to instantly translate a block of Arabic text to English without running an entire audit.
  
* **`POST /logo/detect`**  
  * **When to use**: Use this if you want to scan a certificate image to prove it actually has a real agency seal or logo stamped on it.
