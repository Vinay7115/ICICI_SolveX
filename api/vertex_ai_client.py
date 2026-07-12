import os
import json
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig, HarmCategory, HarmBlockThreshold
from typing import Dict, Any, Optional, List

def _build_openapi_schema(target_schema: Dict[str, Any]) -> Dict[str, Any]:
    properties = {}
    for key, value in target_schema.items():
        if isinstance(value, dict):
            if "value" in value:
                # Leaf node
                properties[key] = {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string", "nullable": True},
                        "ocr_confidence": {"type": "number", "nullable": True},
                        "extraction_confidence": {"type": "number"},
                        "source_text": {"type": "string", "nullable": True},
                    },
                }
            else:
                # Nested group
                properties[key] = _build_openapi_schema(value)
        elif isinstance(value, list):
            if len(value) > 0 and isinstance(value[0], dict):
                # Array of objects
                properties[key] = {
                    "type": "array",
                    "items": _build_openapi_schema(value[0])
                }
            else:
                # Empty array (like PolicyNumbers: []) -> assume array of strings
                properties[key] = {
                    "type": "array",
                    "items": {"type": "string", "nullable": True}
                }
        else:
            # Fallback
            properties[key] = {"type": "string", "nullable": True}
    
    return {
        "type": "object",
        "properties": properties,
    }

def _run_extraction(ocr_json: Dict[str, Any], target_schema: Dict[str, Any], project_id: str, location: str) -> Dict[str, Any]:
    vertexai.init(project=project_id, location=location)
    model = GenerativeModel("gemini-2.5-flash")
    
    generation_config = GenerationConfig(
        response_mime_type="application/json",
        max_output_tokens=65536
    )
    
    text_content = ocr_json.get("text", "") if isinstance(ocr_json, dict) else str(ocr_json)
    conf_text = ocr_json.get("conf_text", "") if isinstance(ocr_json, dict) else ""
    form_fields = ocr_json.get("form_fields", [])
    
    # Build a compact form-field summary so the LLM knows what checkboxes/fields Document AI detected
    form_field_lines = []
    for ff in form_fields[:80]:  # cap to avoid token explosion
        fname = ff.get("field_name", "").strip()
        fval  = ff.get("field_value", "").strip()
        fconf = ff.get("confidence", "")
        if fname:
            form_field_lines.append(f"  {fname}: {fval} (conf={fconf})")
    form_fields_str = "\n".join(form_field_lines) if form_field_lines else "(none)"
    
    prompt = f"""You are a document data extraction engine for insurance claim processing.
Extract fields from the provided Google Cloud Document AI output and return ONLY a valid JSON object.
No markdown, no explanation, no preamble. Start with {{ and end with }}.

## INPUTS
- DOCUMENT TEXT: Full OCR text of the document in reading order.
- CONFIDENCE MAP: Per-word OCR confidence as "Word|Score" pairs.
- FORM FIELDS: Structured key-value pairs and checkboxes detected by Document AI (most reliable for form fields and checkboxes).

## FIELD FORMAT
Every document content field must be:
{{"value": <string or null>, "ocr_confidence": <float 0-100 or null>, "extraction_confidence": <float 0.0-1.0>, "source_text": <exact raw substring or null>}}
Metadata fields (document_id, document_type, file_name, uploaded_by, uploaded_at, ocr_confidence, trust_score, document_language, pages, is_handwritten, is_blurry, is_tampered, verification_status, validation_flags) use their primitive/list types as shown in the schema.
Array fields: return a JSON array; scalar elements use the four-key structure; object elements use nested four-key structures.

## EXTRACTION RULES
1. STRICT SCHEMA MATCH — output only keys defined in the schema plus UnmappedFields and LowConfidenceFields. Never flatten nested objects or invent keys.
2. NULL CONSISTENCY — use JSON null (never "") for any field with no confidently extracted value.
3. NO HALLUCINATION — if a field is absent, return {{"value": null, "ocr_confidence": null, "extraction_confidence": 0.0, "source_text": null}}.
4. VALUE NORMALIZATION:
   - Dates → DD/MM/YYYY (or MM/YYYY if day is absent).
   - Phone numbers → digits only, keep country code if present, no spaces/dashes.
   - Names → Title Case, single spaces only.
   - PAN → uppercase, no spaces.
   - Pincode → exactly 6 digits as string.
   - Booleans → true/false only.
   - Enum/checkbox → output the selected label exactly as it appears in the schema options.
5. CHECKBOXES — prefer FORM FIELDS for checkbox detection (Document AI is most reliable). Extract only the checked/selected option. Never output the unchecked option, never guess. For boolean Yes/No fields output true/false.
6. MASKED / REDACTED DATA — copy placeholders (XXXX, ****, [Redacted]) AS-IS. Never invent missing digits.
7. LABEL vs VALUE — field labels, headers, and OCR noise are NOT values. If the value after a label is absent, set null.
8. NO CROSS-FIELD CONTAMINATION — extract each value only from its own section/context. Do not reuse nearby numbers or strings for a different field.
9. DEPENDENCY LOGIC — if a parent boolean field is false/null, all its dependent detail fields must be null.
10. INDIAN NAME PREFIXES — S/O, D/O → FatherName | W/O, H/O → SpouseName | C/O → GuardianName/CareOf | M/O → MotherName.
11. ADDRESS HIERARCHY — populate each address level (House/Building/Street/Area/VillageTownCity/District/State/Country/Pincode) only with its own value. Never duplicate a value across levels. If a level is absent, set null.
12. MRZ / BARCODES — if present, extract verbatim into dedicated schema fields. MRZ overrides conflicting human-readable fields; note conflicts in AdditionalRemarks.
13. BOILERPLATE — do not extract legal notices, warnings, printed instructions, or boilerplate text.
14. CONFIDENCE MATH:
    - ocr_confidence: look up the extracted words in CONFIDENCE MAP, average their scores, round to 2 decimal places. If words not found in map, set null.
    - extraction_confidence: 0.95-1.0 = label clear + value unambiguous | 0.80-0.94 = slightly ambiguous | 0.60-0.79 = inferred from context | 0.40-0.59 = best guess | 0.0-0.39 = very uncertain.
    - These two scores are fully independent.
15. UNMAPPED FIELDS — populate UnmappedFields with genuine document data that has no schema field. Each entry: {{"key": "<name>", "value": "<val>", "ocr_confidence": <float or null>, "extraction_confidence": <float>, "source_text": "<raw>", "reason": "<why it does not map>"}}. Exclude boilerplate, labels, and noise.
16. LOW CONFIDENCE FLAGS — add to LowConfidenceFields the dot-path of any field where ocr_confidence < 70 OR extraction_confidence < 0.65. Example: ["LifeAssured.DateOfDeath", "Claimant.PAN"].
17. DEATH CATEGORY (ClaimantStatementForm and DeathCertificate only) — populate DeathCategory with exactly "NATURAL_OR_MEDICAL" (illness, disease, medical condition) or "UNNATURAL" (accident, fall, drowning, murder, suicide, poisoning, burns, electrocution, etc.), based solely on CauseOfDeath and NatureOfDeath text. If absent/illegible, set null + extraction_confidence 0.0.
18. DUPLICATE SCHEMA FIELDS — if the schema has overlapping fields (e.g. AadhaarNumber vs MaskedAadhaarNumber), populate each strictly by its own definition. If only one version is visible, leave the other null.

## SCHEMA (OUTPUT TEMPLATE)
{json.dumps(target_schema, indent=2)}

## FORM FIELDS (Document AI detected — highest reliability for form/checkbox values)
{form_fields_str}

## DOCUMENT TEXT
{text_content}

## CONFIDENCE MAP (Word|Confidence)
{conf_text}

## OUTPUT
Return only the completed JSON object.
"""
    
    safety_settings = {
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
    }
    try:
        response = model.generate_content(prompt, generation_config=generation_config, safety_settings=safety_settings)
        
        if hasattr(response, "prompt_feedback") and response.prompt_feedback.block_reason:
            return {"error": f"Prompt blocked by safety filters: {response.prompt_feedback.block_reason}"}
            
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        
        return json.loads(text)
    except Exception as e:
        raw = getattr(response, "text", str(response)) if 'response' in locals() else ""
        return {"error": f"Failed to parse Gemini output: {str(e)}", "raw_output": raw}

def extract_structured_data(ocr_json: Dict[str, Any], target_schema: Dict[str, Any]) -> Dict[str, Any]:
    project_id = os.getenv("GCP_PROJECT_ID")
    location = os.getenv("GCP_LOCATION", "us-central1")
    
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is missing in environment variables.")
        
    keys = list(target_schema.keys())
    # The user suggested splitting the schema in half for large schemas to avoid cutoff
    if len(keys) > 20:
        mid = len(keys) // 2
        schema_part1 = {k: target_schema[k] for k in keys[:mid]}
        schema_part2 = {k: target_schema[k] for k in keys[mid:]}
        
        print("[GCP VERTEX AI] Schema is large. Running extraction in 2 chunks...")
        result1 = _run_extraction(ocr_json, schema_part1, project_id, location)
        if "error" in result1:
            return result1
            
        result2 = _run_extraction(ocr_json, schema_part2, project_id, location)
        if "error" in result2:
            return result2
            
        result1.update(result2)
        return result1
    else:
        return _run_extraction(ocr_json, target_schema, project_id, location)

def generate_text_vertexai(prompt: str, image_data_urls: Optional[List[str]] = None) -> str:
    project_id = os.getenv("GCP_PROJECT_ID")
    location = os.getenv("GCP_LOCATION", "us-central1")
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is missing in environment variables.")
        
    try:
        from vertexai.generative_models import Part
        import base64
        
        vertexai.init(project=project_id, location=location)
        model = GenerativeModel("gemini-2.5-flash")
        generation_config = GenerationConfig(
            response_mime_type="application/json",
            max_output_tokens=65536
        )
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        }
        
        contents = [prompt]
        if image_data_urls:
            for url in image_data_urls:
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    continue
                header, b64_data = url.split(",", 1)
                mime_type = header.split(";")[0].split(":")[1]
                data = base64.b64decode(b64_data)
                contents.append(Part.from_data(data, mime_type))
                
        response = model.generate_content(contents, generation_config=generation_config, safety_settings=safety_settings)
        
        if hasattr(response, "prompt_feedback") and response.prompt_feedback.block_reason:
            raise ValueError(f"Prompt blocked by safety filters: {response.prompt_feedback.block_reason}")
            
        text = response.text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()
        
    except Exception as e:
        if "credentials" in str(e).lower() or "auth" in str(e).lower() or "defaultcredentials" in str(e).lower():
            raise ValueError(f"Vertex AI Authentication Failed: Please check GOOGLE_APPLICATION_CREDENTIALS in your .env file. Underlying error: {str(e)}")
        raise e

