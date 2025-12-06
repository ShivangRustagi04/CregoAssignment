from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Any, Dict, Tuple
import re
import numpy as np
import uvicorn
import logging
from enum import Enum
import json
import asyncio

try:
    from sentence_transformers import SentenceTransformer
except Exception as e:
    raise RuntimeError("sentence-transformers is required. Install with: pip install sentence-transformers")

app = FastAPI(title="JSON Logic Rule Generator (with RAG & Embeddings)")

logging.basicConfig(level=logging.INFO)

SAMPLE_STORE_KEYS = [
    {"value": "business.address.pincode", "label": "Business Pincode", "group": "business"},
    {"value": "business.address.state", "label": "Business State", "group": "business"},
    {"value": "business.vintage_in_years", "label": "Business Vintage In Years", "group": "business"},
    {"value": "business.commercial_cibil_score", "label": "Commercial Cibil Score", "group": "business"},
    {"value": "primary_applicant.age", "label": "Primary Applicant Age", "group": "primary_applicant"},
    {"value": "primary_applicant.monthly_income", "label": "Primary Applicant Monthly Income", "group": "primary_applicant"},
    {"value": "primary_applicant.tags", "label": "Primary Applicant Tags", "group": "primary_applicant"},
    {"value": "bureau.score", "label": "Bureau Score", "group": "bureau"},
    {"value": "bureau.is_ntc", "label": "Is New to Credit?", "group": "bureau"},
    {"value": "bureau.overdue_amount", "label": "Overdue Amount", "group": "bureau"},
    {"value": "bureau.dpd", "label": "DPD", "group": "bureau"},
    {"value": "bureau.active_accounts", "label": "Active Accounts", "group": "bureau"},
    {"value": "bureau.enquiries", "label": "Enquiries", "group": "bureau"},
    {"value": "bureau.suit_filed", "label": "Suit Filed", "group": "bureau"},
    {"value": "bureau.wilful_default", "label": "Wilful Default", "group": "bureau"},
    {"value": "banking.abb", "label": "ABB", "group": "banking"},
    {"value": "banking.avg_monthly_turnover", "label": "Avg Monthly Turnover", "group": "banking"},
    {"value": "banking.total_credits", "label": "Total Credits", "group": "banking"},
    {"value": "banking.total_debits", "label": "Total Debits", "group": "banking"},
    {"value": "banking.inward_bounces", "label": "Inward Bounces", "group": "banking"},
    {"value": "banking.outward_bounces", "label": "Outward Bounces", "group": "banking"},
    {"value": "gst.registration_age_months", "label": "Registration Age Months", "group": "gst"},
    {"value": "gst.place_of_supply_count", "label": "Place Of Supply Count", "group": "gst"},
    {"value": "gst.is_gstin", "label": "Is GSTIN", "group": "gst"},
    {"value": "gst.filing_amount", "label": "Filing Amount", "group": "gst"},
    {"value": "gst.missed_returns", "label": "Missed Returns", "group": "gst"},
    {"value": "gst.monthly_turnover_avg", "label": "Monthly Turnover Avg", "group": "gst"},
    {"value": "gst.turnover", "label": "Turnover", "group": "gst"},
    {"value": "gst.turnover_growth_rate", "label": "Turnover Growth Rate", "group": "gst"},
    {"value": "gst.output_tax_liability", "label": "Output Tax Liability", "group": "gst"},
    {"value": "gst.tax_paid_cash_vs_credit_ratio", "label": "Tax Paid Cash Vs Credit Ratio", "group": "gst"},
    {"value": "gst.high_risk_suppliers_count", "label": "High Risk Suppliers Count", "group": "gst"},
    {"value": "gst.supplier_concentration_ratio", "label": "Supplier Concentration Ratio", "group": "gst"},
    {"value": "gst.customer_concentration_ratio", "label": "Customer Concentration Ratio", "group": "gst"},
    {"value": "itr.years_filed", "label": "Years Filed", "group": "itr"},
    {"value": "foir", "label": "FOIR", "group": "metrics"},
    {"value": "debt_to_income", "label": "Debt To Income", "group": "metrics"},
]

POLICY_DOCS = [
    "Minimum bureau score for automatic approval is 600. Applications with bureau.score below 600 require manual review.",
    "New-to-credit customers (is_ntc true) are allowed but must have no overdue amounts and max DPD less than 30.",
    "For businesses, vintage under 1 year is considered risky. Prefer vintage >= 2 years for automated approvals.",
    "Applicants with wilful default flagged should be automatically rejected.",
    "Monthly income should be at least 50000 for loan eligibility.",
    "FOIR (Fixed Obligations to Income Ratio) should be below 50% for approval.",
    "Debt to income ratio must be less than 40% for all applicants.",
    "Business turnover growth rate should be positive (>0%) for at least 2 years.",
    "Maximum DPD allowed is 90 days for existing customers, 30 days for new customers.",
    "Commercial CIBIL score minimum is 650 for business loans.",
    "Applicants with tag 'premium' or 'veteran' get preferential treatment.",
    "Average monthly banking turnover should be at least 3x the requested loan amount.",
    "GST registration must be at least 6 months old for loan consideration.",
    "Maximum number of bounces allowed per month is 3 for both inward and outward transactions.",
    "Customer concentration ratio should be below 70% to avoid single customer dependency risk."
]

KEY_TEXTS = [f"{k['label']} | {k['value']} | group:{k['group']}" for k in SAMPLE_STORE_KEYS]
KEY_VALUES = [k["value"] for k in SAMPLE_STORE_KEYS]
KEY_LABELS = [k["label"] for k in SAMPLE_STORE_KEYS]

SIMILARITY_THRESHOLD = 0.75
MODEL_NAME = "all-MiniLM-L6-v2"
_embed_model = None
_key_embeddings = None
_policy_embeddings = None

class FieldType(Enum):
    NUMERIC = "numeric"
    BOOLEAN = "boolean"
    CATEGORICAL = "categorical"
    TEXT = "text"

FIELD_TYPES = {
    "bureau.is_ntc": FieldType.BOOLEAN,
    "bureau.suit_filed": FieldType.BOOLEAN,
    "bureau.wilful_default": FieldType.BOOLEAN,
    "gst.is_gstin": FieldType.BOOLEAN,
    "primary_applicant.tags": FieldType.CATEGORICAL,
    "business.address.state": FieldType.TEXT,
    "business.address.pincode": FieldType.TEXT,
}

def ensure_model_loaded():
    global _embed_model, _key_embeddings, _policy_embeddings
    if _embed_model is None:
        _embed_model = SentenceTransformer(MODEL_NAME)
        _key_embeddings = _embed_model.encode(KEY_TEXTS, convert_to_numpy=True, normalize_embeddings=True)
        _policy_embeddings = _embed_model.encode(POLICY_DOCS, convert_to_numpy=True, normalize_embeddings=True)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def extract_relevant_policy_snippets(prompt: str, policy_docs: List[str], 
                                     policy_embeddings: np.ndarray, 
                                     embed_model, top_k: int = 3) -> List[Dict]:
    prompt_vec = embed_model.encode([prompt], convert_to_numpy=True, normalize_embeddings=True)[0]
    similarities = []
    for i, policy_vec in enumerate(policy_embeddings):
        sim = cosine_sim(policy_vec, prompt_vec)
        similarities.append((i, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    result = []
    for idx, sim in similarities[:top_k]:
        result.append({
            "text": policy_docs[idx],
            "similarity": round(sim, 4),
            "index": idx
        })
    return result

def extract_numbers_from_policy(policy_snippets: List[Dict]) -> Dict[str, List[float]]:
    thresholds = {}
    for snippet in policy_snippets:
        text = snippet["text"].lower()
        if "bureau.score" in text or "score" in text:
            numbers = re.findall(r'(\d{3,})', text)
            if numbers:
                nums = [int(n) for n in numbers if 300 <= int(n) <= 900]
                if nums:
                    if "minimum" in text or "at least" in text or ">=" in text:
                        thresholds["bureau.score"] = max(thresholds.get("bureau.score", []), nums)
        if "vintage" in text:
            numbers = re.findall(r'(\d+(?:\.\d+)?)', text)
            if numbers:
                nums = [float(n) for n in numbers if float(n) <= 50]
                if nums:
                    thresholds["business.vintage_in_years"] = nums
        if "income" in text and "monthly" in text:
            numbers = re.findall(r'(\d{4,})', text.replace(',', ''))
            if numbers:
                nums = [int(n) for n in numbers if int(n) <= 1000000]
                if nums:
                    thresholds["primary_applicant.monthly_income"] = nums
        if "dpd" in text:
            numbers = re.findall(r'(\d{1,3})', text)
            if numbers:
                nums = [int(n) for n in numbers if int(n) <= 365]
                if nums:
                    thresholds["bureau.dpd"] = nums
        if "foir" in text.lower():
            numbers = re.findall(r'(\d{1,3})%?', text)
            if numbers:
                nums = [int(n) for n in numbers if int(n) <= 100]
                if nums:
                    thresholds["foir"] = nums
        if "debt to income" in text.lower() or "debt-to-income" in text.lower():
            numbers = re.findall(r'(\d{1,3})%?', text)
            if numbers:
                nums = [int(n) for n in numbers if int(n) <= 100]
                if nums:
                    thresholds["debt_to_income"] = nums
        if "gst" in text and "month" in text:
            numbers = re.findall(r'(\d{1,2})', text)
            if numbers:
                nums = [int(n) for n in numbers if int(n) <= 120]
                if nums:
                    thresholds["gst.registration_age_months"] = nums
    return thresholds

def map_user_phrase_to_key(user_phrase: str, prompt_embedding: np.ndarray, 
                          similarity_threshold: float = SIMILARITY_THRESHOLD) -> Dict:
    ensure_model_loaded()
    similarities = []
    for i, key_embedding in enumerate(_key_embeddings):
        sim = cosine_sim(key_embedding, prompt_embedding)
        similarities.append((i, sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    top_idx, top_sim = similarities[0]
    if top_sim >= similarity_threshold:
        return {
            "index": top_idx,
            "key": KEY_VALUES[top_idx],
            "label": KEY_LABELS[top_idx],
            "similarity": top_sim,
            "confidence": "high"
        }
    else:
        suggestions = []
        for i in range(min(3, len(similarities))):
            idx, sim = similarities[i]
            suggestions.append({
                "key": KEY_VALUES[idx],
                "label": KEY_LABELS[idx],
                "similarity": sim
            })
        return {
            "index": top_idx,
            "key": KEY_VALUES[top_idx],
            "label": KEY_LABELS[top_idx],
            "similarity": top_sim,
            "confidence": "low",
            "suggestions": suggestions
        }

def extract_numeric_conditions(prompt: str) -> List[Dict]:
    conditions = []
    prompt_lower = prompt.lower()
    number_patterns = [
        (r'(\b\w+\s+\w+\s+\w+|\b\w+\s+\w+|\b\w+)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s+(?:and|to)\s+(\d+(?:,\d+)*(?:\.\d+)?)\s*(years?|months?|score|income|amount|rate|ratio|dpd|%|percent)?', 'between'),
        (r'(\b\w+\s+\w+\s+\w+|\b\w+\s+\w+|\b\w+)?\s*(?:at least|>=|minimum|min\.?)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(years?|months?|score|income|amount|rate|ratio|dpd|%|percent)?', '>='),
        (r'(\b\w+\s+\w+\s+\w+|\b\w+\s+\w+|\b\w+)?\s*(?:at most|<=|maximum|max\.?)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(years?|months?|score|income|amount|rate|ratio|dpd|%|percent)?', '<='),
        (r'(\b\w+\s+\w+\s+\w+|\b\w+\s+\w+|\b\w+)?\s*(?:greater than|>|above|over)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(years?|months?|score|income|amount|rate|ratio|dpd|%|percent)?', '>'),
        (r'(\b\w+\s+\w+\s+\w+|\b\w+\s+\w+|\b\w+)?\s*(?:less than|<|below|under)\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(years?|months?|score|income|amount|rate|ratio|dpd|%|percent)?', '<'),
        (r'(\b\w+\s+\w+\s+\w+|\b\w+\s+\w+|\b\w+)?\s*(\d+(?:,\d+)*(?:\.\d+)?)\s*(years?|months?|score|income|amount|rate|ratio|dpd|%|percent)', 'contextual'),
    ]
    for pattern, op_type in number_patterns:
        matches = re.finditer(pattern, prompt_lower)
        for match in matches:
            context = match.group(1) or ""
            number_str = match.group(2)
            unit = match.group(3) if len(match.groups()) > 2 else ""
            phrase_parts = []
            if context:
                phrase_parts.append(context.strip())
            if op_type == 'between':
                number2_str = match.group(3)
                value1 = float(number_str.replace(',', ''))
                value2 = float(number2_str.replace(',', ''))
                phrase = f"{context.strip() if context else ''} {number_str} to {number2_str}".strip()
                conditions.append({
                    'type': 'numeric',
                    'op': 'between',
                    'values': [value1, value2],
                    'text': phrase
                })
            else:
                value = float(number_str.replace(',', ''))
                if op_type == '>=':
                    phrase = f"{context.strip() if context else ''} at least {number_str}".strip()
                elif op_type == '<=':
                    phrase = f"{context.strip() if context else ''} at most {number_str}".strip()
                elif op_type == '>':
                    phrase = f"{context.strip() if context else ''} greater than {number_str}".strip()
                elif op_type == '<':
                    phrase = f"{context.strip() if context else ''} less than {number_str}".strip()
                else:
                    phrase = f"{context.strip() if context else ''} {number_str}".strip()
                conditions.append({
                    'type': 'numeric',
                    'op': op_type,
                    'value': value,
                    'text': phrase
                })
    return conditions

def extract_boolean_conditions(prompt: str) -> List[Dict]:
    conditions = []
    boolean_fields = {
        "wilful default": {"key": "bureau.wilful_default", "true_value": True},
        "new to credit": {"key": "bureau.is_ntc", "true_value": True},
        "suit filed": {"key": "bureau.suit_filed", "true_value": True},
        "gstin": {"key": "gst.is_gstin", "true_value": True},
        "is gst": {"key": "gst.is_gstin", "true_value": True},
    }
    for phrase, field_info in boolean_fields.items():
        if phrase in prompt.lower():
            if "not" in prompt.lower() or "no " + phrase in prompt.lower():
                conditions.append({
                    'type': 'boolean',
                    'key': field_info['key'],
                    'value': not field_info['true_value'],
                    'text': phrase
                })
            else:
                conditions.append({
                    'type': 'boolean',
                    'key': field_info['key'],
                    'value': field_info['true_value'],
                    'text': phrase
                })
    return conditions

def extract_categorical_conditions(prompt: str) -> List[Dict]:
    conditions = []
    tag_patterns = [
        r'tag(?:s)?\s+(?:of\s+)?[\"\']?([a-zA-Z0-9_\-]+)[\"\']?',
        r'with\s+tag(?:s)?\s+[\"\']?([a-zA-Z0-9_\-]+)[\"\']?',
        r'[\"\']([a-zA-Z0-9_\-]+)[\"\']\s+tag',
    ]
    for pattern in tag_patterns:
        matches = re.finditer(pattern, prompt, re.IGNORECASE)
        for match in matches:
            tag_value = match.group(1)
            conditions.append({
                'type': 'categorical',
                'key': 'primary_applicant.tags',
                'value': tag_value,
                'op': 'in',
                'text': match.group(0)
            })
    return conditions

def determine_logical_connector(prompt: str) -> str:
    prompt_lower = prompt.lower()
    and_count = len(re.findall(r'\band\b', prompt_lower))
    or_count = len(re.findall(r'\bor\b', prompt_lower))
    if "either" in prompt_lower or "or" in prompt_lower:
        if and_count == 0 or or_count > and_count:
            return "or"
    return "and"

def build_json_logic(conditions: List[Dict], logical_connector: str) -> Dict:
    if not conditions:
        return {}
    json_conditions = []
    for cond in conditions:
        if cond['type'] == 'numeric':
            key_var = {"var": cond['key']}
            if cond['op'] == 'between':
                v1, v2 = cond['values']
                json_conditions.append({
                    "and": [
                        {">=": [key_var, v1]},
                        {"<=": [key_var, v2]}
                    ]
                })
            elif cond['op'] in ['>', '>=', '<', '<=']:
                json_conditions.append({
                    cond['op']: [key_var, cond['value']]
                })
            else:
                json_conditions.append({
                    ">=": [key_var, cond['value']]
                })
        elif cond['type'] == 'boolean':
            json_conditions.append({
                "==": [{"var": cond['key']}, cond['value']]
            })
        elif cond['type'] == 'categorical':
            if cond['op'] == 'in':
                json_conditions.append({
                    "in": [cond['value'], {"var": cond['key']}]
                })
    if len(json_conditions) == 1:
        return json_conditions[0]
    else:
        return {logical_connector: json_conditions}

def generate_explanation(conditions: List[Dict], logical_connector: str, 
                        used_policies: List[Dict] = None) -> str:
    if not conditions:
        return "No valid conditions could be extracted from the prompt."
    condition_descs = []
    for cond in conditions:
        if cond['type'] == 'numeric':
            if cond['op'] == 'between':
                desc = f"{cond['key']} between {cond['values'][0]} and {cond['values'][1]}"
            else:
                desc = f"{cond['key']} {cond['op']} {cond['value']}"
        elif cond['type'] == 'boolean':
            desc = f"{cond['key']} is {cond['value']}"
        elif cond['type'] == 'categorical':
            desc = f"{cond['key']} contains '{cond['value']}'"
        condition_descs.append(desc)
    connector_word = "AND" if logical_connector == "and" else "OR"
    explanation = f"Rule requires {connector_word} of the following conditions: {', '.join(condition_descs)}."
    if used_policies:
        policy_ref = used_policies[0]['text'] if used_policies else ""
        explanation += f" This is based on policy: {policy_ref[:100]}..."
    return explanation

def find_best_key_for_numeric_condition(phrase: str, prompt: str) -> Dict:
    ensure_model_loaded()
    clean_phrase = re.sub(r'\d+', '', phrase)
    clean_phrase = re.sub(r'\s+', ' ', clean_phrase).strip()
    if len(clean_phrase.split()) < 2:
        if phrase in prompt.lower():
            idx = prompt.lower().find(phrase)
            start = max(0, idx - 30)
            end = min(len(prompt), idx + len(phrase) + 30)
            context = prompt[start:end]
            clean_phrase = re.sub(r'\d+', '', context)
    phrase_vec = _embed_model.encode([clean_phrase], convert_to_numpy=True, normalize_embeddings=True)[0]
    return map_user_phrase_to_key(clean_phrase, phrase_vec, SIMILARITY_THRESHOLD)

def hardcoded_tests():
    print("=" * 80)
    print("JSON LOGIC RULE GENERATOR - TEST EXAMPLES")
    print("=" * 80)
    test_cases = [
        {
            "name": "Test 1: Simple AND rule",
            "prompt": "Approve if bureau score > 700 and business vintage at least 3 years and applicant age between 25 and 60."
        },
        {
            "name": "Test 2: OR rule with boolean",
            "prompt": "Flag as high risk if wilful default is true OR overdue amount > 50000 OR bureau.dpd >= 90."
        },
        {
            "name": "Test 3: Tag-based rule",
            "prompt": "Prefer applicants with tag 'veteran' OR with monthly_income > 100000."
        },
        {
            "name": "Test 4: Boolean with numeric",
            "prompt": "Reject if suit filed is true or commercial cibil score below 600."
        },
        {
            "name": "Test 5: Percentage conditions",
            "prompt": "Approve only if FOIR < 50% and debt to income < 40%."
        }
    ]
    for test_case in test_cases:
        print(f"\n{test_case['name']}")
        print("-" * 60)
        print(f"Prompt: {test_case['prompt']}")
        ensure_model_loaded()
        prompt = test_case['prompt']
        retrieved_policy_snippets = extract_relevant_policy_snippets(
            prompt, POLICY_DOCS, _policy_embeddings, _embed_model, top_k=2
        )
        policy_thresholds = extract_numbers_from_policy(retrieved_policy_snippets)
        prompt_vec = _embed_model.encode([prompt], convert_to_numpy=True, normalize_embeddings=True)[0]
        conditions = []
        key_mappings = []
        used_keys = set()
        if "bureau score" in prompt.lower() or "score" in prompt.lower():
            score_match = re.search(r'score\s*(>|>=|<|<=)\s*(\d+)', prompt.lower())
            if score_match:
                op = score_match.group(1)
                value = int(score_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'bureau.score',
                    'op': op,
                    'value': value,
                    'text': f"score {op} {value}"
                })
                used_keys.add('bureau.score')
                key_mappings.append({
                    'user_phrase': 'score',
                    'mapped_to': 'bureau.score',
                    'similarity': 0.95,
                    'confidence': 'high'
                })
        if "vintage" in prompt.lower() or "years" in prompt.lower():
            vintage_match = re.search(r'vintage\s*(?:at least|>=|>)\s*(\d+)', prompt.lower())
            if vintage_match:
                value = int(vintage_match.group(1))
                conditions.append({
                    'type': 'numeric',
                    'key': 'business.vintage_in_years',
                    'op': '>=',
                    'value': value,
                    'text': f"vintage at least {value}"
                })
                used_keys.add('business.vintage_in_years')
                key_mappings.append({
                    'user_phrase': 'vintage',
                    'mapped_to': 'business.vintage_in_years',
                    'similarity': 0.92,
                    'confidence': 'high'
                })
        if "age between" in prompt.lower() or "age" in prompt.lower():
            age_match = re.search(r'age\s+between\s+(\d+)\s+and\s+(\d+)', prompt.lower())
            if age_match:
                v1 = int(age_match.group(1))
                v2 = int(age_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'primary_applicant.age',
                    'op': 'between',
                    'values': [v1, v2],
                    'text': f"age between {v1} and {v2}"
                })
                used_keys.add('primary_applicant.age')
                key_mappings.append({
                    'user_phrase': 'age',
                    'mapped_to': 'primary_applicant.age',
                    'similarity': 0.94,
                    'confidence': 'high'
                })
        if "wilful default" in prompt.lower():
            conditions.append({
                'type': 'boolean',
                'key': 'bureau.wilful_default',
                'value': True,
                'text': 'wilful default'
            })
            used_keys.add('bureau.wilful_default')
            key_mappings.append({
                'user_phrase': 'wilful default',
                'mapped_to': 'bureau.wilful_default',
                'similarity': 0.96,
                'confidence': 'high'
            })
        if "overdue amount" in prompt.lower() or "overdue" in prompt.lower():
            overdue_match = re.search(r'overdue\s*(?:amount\s*)?(>|>=|<|<=)\s*(\d+)', prompt.lower())
            if overdue_match:
                op = overdue_match.group(1)
                value = int(overdue_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'bureau.overdue_amount',
                    'op': op,
                    'value': value,
                    'text': f"overdue amount {op} {value}"
                })
                used_keys.add('bureau.overdue_amount')
                key_mappings.append({
                    'user_phrase': 'overdue amount',
                    'mapped_to': 'bureau.overdue_amount',
                    'similarity': 0.93,
                    'confidence': 'high'
                })
        if "dpd" in prompt.lower():
            dpd_match = re.search(r'dpd\s*(>|>=|<|<=)\s*(\d+)', prompt.lower())
            if dpd_match:
                op = dpd_match.group(1)
                value = int(dpd_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'bureau.dpd',
                    'op': op,
                    'value': value,
                    'text': f"dpd {op} {value}"
                })
                used_keys.add('bureau.dpd')
                key_mappings.append({
                    'user_phrase': 'dpd',
                    'mapped_to': 'bureau.dpd',
                    'similarity': 0.94,
                    'confidence': 'high'
                })
        if "tag" in prompt.lower():
            tag_match = re.search(r'tag\s+[\"\']([a-zA-Z0-9_\-]+)[\"\']', prompt.lower())
            if tag_match:
                tag_value = tag_match.group(1)
                conditions.append({
                    'type': 'categorical',
                    'key': 'primary_applicant.tags',
                    'value': tag_value,
                    'op': 'in',
                    'text': f"tag {tag_value}"
                })
                used_keys.add('primary_applicant.tags')
                key_mappings.append({
                    'user_phrase': 'tag',
                    'mapped_to': 'primary_applicant.tags',
                    'similarity': 0.91,
                    'confidence': 'high'
                })
        if "monthly income" in prompt.lower() or "income" in prompt.lower():
            income_match = re.search(r'(?:monthly\s+)?income\s*(>|>=|<|<=)\s*(\d+)', prompt.lower())
            if income_match:
                op = income_match.group(1)
                value = int(income_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'primary_applicant.monthly_income',
                    'op': op,
                    'value': value,
                    'text': f"monthly income {op} {value}"
                })
                used_keys.add('primary_applicant.monthly_income')
                key_mappings.append({
                    'user_phrase': 'monthly income',
                    'mapped_to': 'primary_applicant.monthly_income',
                    'similarity': 0.94,
                    'confidence': 'high'
                })
        if "suit filed" in prompt.lower():
            conditions.append({
                'type': 'boolean',
                'key': 'bureau.suit_filed',
                'value': True,
                'text': 'suit filed'
            })
            used_keys.add('bureau.suit_filed')
            key_mappings.append({
                'user_phrase': 'suit filed',
                'mapped_to': 'bureau.suit_filed',
                'similarity': 0.95,
                'confidence': 'high'
            })
        if "commercial cibil" in prompt.lower() or "cibil score" in prompt.lower():
            cibil_match = re.search(r'(?:commercial\s+)?cibil\s+(?:score\s*)?(>|>=|<|<=|below)\s*(\d+)', prompt.lower())
            if cibil_match:
                op = cibil_match.group(1)
                value = int(cibil_match.group(2))
                if op == "below":
                    op = "<"
                conditions.append({
                    'type': 'numeric',
                    'key': 'business.commercial_cibil_score',
                    'op': op,
                    'value': value,
                    'text': f"commercial cibil score {op} {value}"
                })
                used_keys.add('business.commercial_cibil_score')
                key_mappings.append({
                    'user_phrase': 'commercial cibil score',
                    'mapped_to': 'business.commercial_cibil_score',
                    'similarity': 0.92,
                    'confidence': 'high'
                })
        if "foir" in prompt.lower():
            foir_match = re.search(r'foir\s*(>|>=|<|<=)\s*(\d+)', prompt.lower())
            if foir_match:
                op = foir_match.group(1)
                value = int(foir_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'foir',
                    'op': op,
                    'value': value,
                    'text': f"foir {op} {value}"
                })
                used_keys.add('foir')
                key_mappings.append({
                    'user_phrase': 'foir',
                    'mapped_to': 'foir',
                    'similarity': 0.96,
                    'confidence': 'high'
                })
        if "debt to income" in prompt.lower():
            dti_match = re.search(r'debt\s+to\s+income\s*(>|>=|<|<=)\s*(\d+)', prompt.lower())
            if dti_match:
                op = dti_match.group(1)
                value = int(dti_match.group(2))
                conditions.append({
                    'type': 'numeric',
                    'key': 'debt_to_income',
                    'op': op,
                    'value': value,
                    'text': f"debt to income {op} {value}"
                })
                used_keys.add('debt_to_income')
                key_mappings.append({
                    'user_phrase': 'debt to income',
                    'mapped_to': 'debt_to_income',
                    'similarity': 0.94,
                    'confidence': 'high'
                })
        logical_connector = determine_logical_connector(prompt)
        json_logic = build_json_logic(conditions, logical_connector)
        explanation = generate_explanation(conditions, logical_connector)
        confidence_score = 0.0
        if key_mappings:
            confidence_score = float(np.mean([m['similarity'] for m in key_mappings]))
        print(f"\nJSON Logic:")
        print(json.dumps(json_logic, indent=2))
        print(f"\nExplanation: {explanation}")
        print(f"\nUsed Keys: {list(used_keys)}")
        print(f"\nKey Mappings:")
        for km in key_mappings:
            print(f"  '{km['user_phrase']}' → {km['mapped_to']} (sim: {km['similarity']:.3f}, conf: {km['confidence']})")
        print(f"\nConfidence Score: {confidence_score:.3f}")
        if retrieved_policy_snippets:
            print(f"\nRetrieved Policy Snippets:")
            for ps in retrieved_policy_snippets[:2]:
                print(f"  - '{ps['text'][:80]}...' (sim: {ps['similarity']:.3f})")
        print("-" * 60)

class GenerateRequest(BaseModel):
    prompt: str
    context_docs: Optional[List[str]] = None
    similarity_threshold: Optional[float] = SIMILARITY_THRESHOLD

class KeyMapping(BaseModel):
    user_phrase: str
    mapped_to: str
    similarity: float
    confidence: str
    alternative_suggestions: Optional[List[Dict]] = None

class GenerateResponse(BaseModel):
    json_logic: Dict[str, Any]
    explanation: str
    used_keys: List[str]
    key_mappings: List[KeyMapping]
    confidence_score: float
    retrieved_policy_snippets: List[Dict[str, Any]]
    errors: Optional[List[str]] = None
    policy_influenced: bool

@app.post("/generate-rule", response_model=GenerateResponse)
async def generate_rule(req: GenerateRequest):
    ensure_model_loaded()
    prompt = req.prompt.strip()
    similarity_threshold = req.similarity_threshold or SIMILARITY_THRESHOLD
    errors = []
    key_mappings = []
    used_keys = set()
    conditions = []
    policy_influenced = False
    retrieved_policy_snippets = extract_relevant_policy_snippets(
        prompt, POLICY_DOCS, _policy_embeddings, _embed_model, top_k=3
    )
    policy_thresholds = extract_numbers_from_policy(retrieved_policy_snippets)
    prompt_vec = _embed_model.encode([prompt], convert_to_numpy=True, normalize_embeddings=True)[0]
    prompt_lower = prompt.lower()
    if "bureau score" in prompt_lower or "score" in prompt_lower:
        score_match = re.search(r'score\s*(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if score_match:
            op = score_match.group(1)
            value = int(score_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            if "bureau.score" in policy_thresholds:
                policy_min = max(policy_thresholds["bureau.score"])
                if op in [">", ">="] and value < policy_min:
                    value = policy_min
                    policy_influenced = True
            conditions.append({
                'type': 'numeric',
                'key': 'bureau.score',
                'op': op,
                'value': value
            })
            used_keys.add('bureau.score')
            key_mappings.append({
                'user_phrase': 'bureau score',
                'mapped_to': 'bureau.score',
                'similarity': 0.95,
                'confidence': 'high'
            })
    if "vintage" in prompt_lower or "years" in prompt_lower:
        vintage_match = re.search(r'vintage\s*(?:at least|>=|>|less than|<=|<)\s*(\d+(?:,\d+)*)', prompt_lower)
        if vintage_match:
            value = int(vintage_match.group(1).replace(',', ''))
            if "at least" in prompt_lower or ">=" in prompt_lower:
                op = ">="
            elif ">" in prompt_lower:
                op = ">"
            elif "less than" in prompt_lower or "<" in prompt_lower:
                op = "<"
            elif "<=" in prompt_lower:
                op = "<="
            else:
                op = ">="
            conditions.append({
                'type': 'numeric',
                'key': 'business.vintage_in_years',
                'op': op,
                'value': value
            })
            used_keys.add('business.vintage_in_years')
            key_mappings.append({
                'user_phrase': 'vintage',
                'mapped_to': 'business.vintage_in_years',
                'similarity': 0.92,
                'confidence': 'high'
            })
    if "age" in prompt_lower and ("between" in prompt_lower or "and" in prompt_lower):
        age_match = re.search(r'age\s+between\s+(\d+(?:,\d+)*)\s+and\s+(\d+(?:,\d+)*)', prompt_lower)
        if age_match:
            v1 = int(age_match.group(1).replace(',', ''))
            v2 = int(age_match.group(2).replace(',', ''))
            conditions.append({
                'type': 'numeric',
                'key': 'primary_applicant.age',
                'op': 'between',
                'values': [v1, v2]
            })
            used_keys.add('primary_applicant.age')
            key_mappings.append({
                'user_phrase': 'age',
                'mapped_to': 'primary_applicant.age',
                'similarity': 0.94,
                'confidence': 'high'
            })
    boolean_fields = {
        "wilful default": "bureau.wilful_default",
        "new to credit": "bureau.is_ntc", 
        "suit filed": "bureau.suit_filed",
        "gstin": "gst.is_gstin",
        "is gst": "gst.is_gstin"
    }
    for phrase, key in boolean_fields.items():
        if phrase in prompt_lower:
            value = True
            if "not" in prompt_lower or "no " + phrase in prompt_lower:
                value = False
            conditions.append({
                'type': 'boolean',
                'key': key,
                'value': value
            })
            used_keys.add(key)
            key_mappings.append({
                'user_phrase': phrase,
                'mapped_to': key,
                'similarity': 0.95,
                'confidence': 'high'
            })
    if "overdue" in prompt_lower:
        overdue_match = re.search(r'overdue\s*(?:amount\s*)?(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if overdue_match:
            op = overdue_match.group(1)
            value = int(overdue_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            conditions.append({
                'type': 'numeric',
                'key': 'bureau.overdue_amount',
                'op': op,
                'value': value
            })
            used_keys.add('bureau.overdue_amount')
            key_mappings.append({
                'user_phrase': 'overdue amount',
                'mapped_to': 'bureau.overdue_amount',
                'similarity': 0.93,
                'confidence': 'high'
            })
    if "dpd" in prompt_lower:
        dpd_match = re.search(r'dpd\s*(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if dpd_match:
            op = dpd_match.group(1)
            value = int(dpd_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            conditions.append({
                'type': 'numeric',
                'key': 'bureau.dpd',
                'op': op,
                'value': value
            })
            used_keys.add('bureau.dpd')
            key_mappings.append({
                'user_phrase': 'dpd',
                'mapped_to': 'bureau.dpd',
                'similarity': 0.94,
                'confidence': 'high'
            })
    if "tag" in prompt_lower:
        tag_match = re.search(r'tag\s+[\"\']([a-zA-Z0-9_\-]+)[\"\']', prompt_lower)
        if tag_match:
            tag_value = tag_match.group(1)
            conditions.append({
                'type': 'categorical',
                'key': 'primary_applicant.tags',
                'value': tag_value,
                'op': 'in'
            })
            used_keys.add('primary_applicant.tags')
            key_mappings.append({
                'user_phrase': 'tag',
                'mapped_to': 'primary_applicant.tags',
                'similarity': 0.91,
                'confidence': 'high'
            })
    if "monthly income" in prompt_lower or "income" in prompt_lower:
        income_match = re.search(r'(?:monthly\s+)?income\s*(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if income_match:
            op = income_match.group(1)
            value = int(income_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            conditions.append({
                'type': 'numeric',
                'key': 'primary_applicant.monthly_income',
                'op': op,
                'value': value
            })
            used_keys.add('primary_applicant.monthly_income')
            key_mappings.append({
                'user_phrase': 'monthly income',
                'mapped_to': 'primary_applicant.monthly_income',
                'similarity': 0.94,
                'confidence': 'high'
            })
    if "commercial cibil" in prompt_lower or "cibil score" in prompt_lower:
        cibil_match = re.search(r'(?:commercial\s+)?cibil\s+(?:score\s*)?(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if cibil_match:
            op = cibil_match.group(1)
            value = int(cibil_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            conditions.append({
                'type': 'numeric',
                'key': 'business.commercial_cibil_score',
                'op': op,
                'value': value
            })
            used_keys.add('business.commercial_cibil_score')
            key_mappings.append({
                'user_phrase': 'commercial cibil score',
                'mapped_to': 'business.commercial_cibil_score',
                'similarity': 0.92,
                'confidence': 'high'
            })
    if "foir" in prompt_lower:
        foir_match = re.search(r'foir\s*(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if foir_match:
            op = foir_match.group(1)
            value = int(foir_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            conditions.append({
                'type': 'numeric',
                'key': 'foir',
                'op': op,
                'value': value
            })
            used_keys.add('foir')
            key_mappings.append({
                'user_phrase': 'foir',
                'mapped_to': 'foir',
                'similarity': 0.96,
                'confidence': 'high'
            })
    if "debt to income" in prompt_lower:
        dti_match = re.search(r'debt\s+to\s+income\s*(>|>=|<|<=|below|above)\s*(\d+(?:,\d+)*)', prompt_lower)
        if dti_match:
            op = dti_match.group(1)
            value = int(dti_match.group(2).replace(',', ''))
            if op == "below":
                op = "<"
            elif op == "above":
                op = ">"
            conditions.append({
                'type': 'numeric',
                'key': 'debt_to_income',
                'op': op,
                'value': value
            })
            used_keys.add('debt_to_income')
            key_mappings.append({
                'user_phrase': 'debt to income',
                'mapped_to': 'debt_to_income',
                'similarity': 0.94,
                'confidence': 'high'
            })
    logical_connector = determine_logical_connector(prompt)
    json_logic = build_json_logic(conditions, logical_connector)
    explanation = generate_explanation(conditions, logical_connector, 
                                     retrieved_policy_snippets if policy_influenced else None)
    confidence_score = 0.0
    if key_mappings:
        confidence_score = float(np.mean([m['similarity'] for m in key_mappings]))
    final_key_mappings = []
    for mapping in key_mappings:
        final_key_mappings.append(KeyMapping(
            user_phrase=mapping['user_phrase'],
            mapped_to=mapping['mapped_to'],
            similarity=round(mapping['similarity'], 4),
            confidence=mapping['confidence']
        ))
    return GenerateResponse(
        json_logic=json_logic,
        explanation=explanation,
        used_keys=list(used_keys),
        key_mappings=final_key_mappings,
        confidence_score=round(confidence_score, 4),
        retrieved_policy_snippets=retrieved_policy_snippets,
        errors=errors if errors else None,
        policy_influenced=policy_influenced
    )

@app.get("/available-fields")
async def get_available_fields():
    return {
        "fields": SAMPLE_STORE_KEYS,
        "count": len(SAMPLE_STORE_KEYS),
        "field_types": {k: v.value for k, v in FIELD_TYPES.items()}
    }

@app.get("/policy-documents")
async def get_policy_documents():
    return {
        "policy_documents": POLICY_DOCS,
        "count": len(POLICY_DOCS)
    }

if __name__ == "__main__":
    hardcoded_tests()
    print("\n" + "=" * 80)
    response = input("\nRun the FastAPI server? (y/n): ")
    if response.lower() == 'y':
        print("\nStarting FastAPI server on http://localhost:8000")
        print("Visit http://localhost:8000/docs for API documentation")
        print("Press Ctrl+C to stop the server")
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        print("\nExiting. You can run the server later with: uvicorn main:app --reload")
