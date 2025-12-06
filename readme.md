# JSON Logic Rule Generator (with RAG & Embeddings)

Transform plain-English business rules into structured JSON Logic rules that computers can evaluate. Uses AI embeddings for field mapping and retrieval-augmented generation (RAG) from policy documents to produce policy-aware rules.

## Features
- Natural language → JSON Logic conversion
- AI-powered field mapping with similarity/confidence scores
- Policy-aware adjustments using RAG (preloaded policy snippets)
- Confidence scoring and suggestions for ambiguous mappings
- Web UI (Swagger) for no-code usage
- Example prompts and troubleshooting guide

---

## Quick Start (5 minutes)

### Prerequisites
- Python 3.8+

### Setup
Open a terminal in the project folder and create a virtual environment.


```bash
git clone https://github.com/ShivangRustagi04/CregoAssignment

cd CregoAssignment

```
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the server
```bash
python main.py
# or using uvicorn
uvicorn main:app --host 0.0.0.0 --port 8000
```

Open the web UI:
- API docs: http://localhost:8000/docs
- Home: http://localhost:8000

---

## Using the Web Interface (No Coding)

1. Visit http://localhost:8000/docs
2. Find the POST /generate-rule endpoint
3. Click "Try it out"
4. Enter your rule in the `prompt` field and execute

Example prompts:
- Approve if bureau score > 700 and business vintage at least 3 years
- Flag if overdue amount > 50,000 OR dpd >= 90
- Applicants with tag 'veteran' should get priority
- Reject if suit filed is true or commercial cibil score below 600

---
## Hardcoded Test Examples (Built-in Demo)

The server runs a set of built-in test cases on startup to demonstrate mapping, JSON Logic generation, and RAG behavior.

### Run the demo
```bash
python main.py
```

### Included test cases
The project executes 7 predefined cases, including:
- Numeric comparisons (e.g., "bureau score > 700")
- Boolean conditions (e.g., "wilful default is true")
- Tag-based rules (e.g., "tag 'veteran'")
- Complex AND / OR logic combinations
- Unmappable fields (shows top suggestions)
- Range checks and boundary conditions (e.g., age between X and Y)
- Policy-influenced thresholds / edge-case variations

### What each test prints
- Natural language prompt
- Generated JSON Logic
- Human-readable explanation
- Key-to-field mappings with similarity scores and confidence
- Overall confidence score and policy influence status

### Where to review or modify
Open main.py and inspect the hardcoded_tests() function to view or edit the examples and expected outputs.

### Tip
To disable the demo, remove or comment out the call to run_hardcoded_tests() in main.py before starting the server.
## Example Response

```json
{
    "json_logic": {"and":[{">":[{"var":"bureau.score"},700]},{"and":[{">=":[{"var":"primary_applicant.age"},25]},{"<=":[{"var":"primary_applicant.age"},60]}]}]},
    "explanation": "Approve when bureau.score > 700 AND primary_applicant.age between 25 and 60",
    "used_keys": ["bureau.score","primary_applicant.age"],
    "key_mappings": [
        {"user_phrase":"bureau score","mapped_to":"bureau.score","similarity":0.89,"confidence":"high"}
    ],
    "confidence_score": 0.85,
    "policy_influenced": false,
    "retrieved_policy_snippets": []
}
```

---

## Available Data Fields (examples)
- Bureau: bureau.score, bureau.dpd, bureau.wilful_default  
- Business: business.vintage_in_years, business.commercial_cibil_score  
- Applicant: primary_applicant.age, primary_applicant.monthly_income  
- Banking: banking.avg_monthly_turnover, banking.inward_bounces  
- GST: gst.registration_age_months, gst.turnover  
- Financial Ratios: foir, debt_to_income

To list all fields: GET /available-fields

---

## Advanced Features

### 1) Policy Documents (RAG)
- The system searches policy documents and retrieves relevant snippets to influence thresholds or rule wording.
- Example: if policy sets minimum bureau score 600, “good credit” may map to 600.

### 2) Field Mapping with Embeddings
- Uses sentence-transformer embeddings to match user phrases to exact fields and returns similarity/confidence.
- Mapping behavior:
    - ≥ 0.75: automatic mapping
    - < 0.75: suggestions shown (top 3 alternatives)

### 3) Threshold Suggestions
- High confidence: automated
- Low confidence: suggestions
- No match: top N alternatives provided

---

## Best Practices for Prompts
- Be specific: "bureau score > 700"
- Use logical operators: AND / OR
- Include numeric thresholds where applicable
- Mention tags explicitly: "with tag 'veteran'"

Good prompt examples:
- Approve if bureau score > 700 and monthly income > 50,000
- Flag as high risk if wilful default is true OR dpd >= 90 OR overdue amount > 100,000
- Business loan requires GST registration at least 6 months old and turnover > 5,000,000

---

## API Reference

POST /generate-rule
Request body:
```json
{
    "prompt": "Your business rule here",
    "context_docs": ["Optional policy text 1", "Optional policy text 2"],
    "similarity_threshold": 0.75
}
```

Response body:
```json
{
    "json_logic": {},
    "explanation": "",
    "used_keys": [],
    "key_mappings": [],
    "confidence_score": 0.0,
    "retrieved_policy_snippets": [],
    "errors": [],
    "policy_influenced": false
}
```

Helper endpoints:
- GET /available-fields
- GET /policy-documents

---

## Troubleshooting

Common issues:
- "Module not found": pip install sentence-transformers
- Can't connect to localhost: uvicorn main:app --host 0.0.0.0 --port 8000
- Server starts but models take time to load: wait ~30s
- "No conditions found": include explicit numbers or field names
- Low confidence scores: use exact field names from available fields

Error messages:
- "Cannot confidently map...": try alternate wording or check spelling
- "No valid conditions...": add numeric thresholds or clearer phrasing
- "Policy influenced: true": review retrieved snippets and thresholds

---

## Workflow Example

1. Business policy: "Approve loans if credit score > 650 and income > 50,000"
2. Enter: Approve if credit score > 650 and monthly income > 50,000
3. Generated JSON Logic:
```json
{"and":[{">":[{"var":"bureau.score"},650]},{">":[{"var":"primary_applicant.monthly_income"},50000]}]}
```
4. Review explanation, confidence, and any policy influence
5. Deploy or iterate

---

## Contributing & Extensibility
- Add custom policy documents via /policy-documents
- Extend SAMPLE_STORE_KEYS (or equivalent) with new field definitions
- Tune similarity_threshold for mapping sensitivity

---

## Resources
- JSON Logic: https://jsonlogic.com/
- FastAPI: https://fastapi.tiangolo.com/
- Sentence Transformers: https://www.sbert.net/

If you need further edits to structure or tone, provide specific requests.
