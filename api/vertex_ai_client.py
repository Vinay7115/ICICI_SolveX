import os
import json
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig
from typing import Dict, Any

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

def extract_structured_data(ocr_json: Dict[str, Any], target_schema: Dict[str, Any]) -> Dict[str, Any]:
    project_id = os.getenv("GCP_PROJECT_ID")
    location = os.getenv("GCP_LOCATION", "us-central1")
    
    if not project_id:
        raise ValueError("GCP_PROJECT_ID is missing in environment variables.")
        
    vertexai.init(project=project_id, location=location)
    model = GenerativeModel("gemini-2.5-flash")
    
    # The backend schema is too large for Vertex AI's strict OpenAPI FSM generator,
    # which causes a "400 too many states for serving" error.
    # We rely on application/json mode and the strict prompt instructions instead.
    generation_config = GenerationConfig(
        response_mime_type="application/json"
    )
    
    prompt = f"""
    You are an expert document data extraction engine.
    Extract structured data from the provided Google Cloud Document AI OCR JSON.
    
    OCR JSON:
    {json.dumps(ocr_json, indent=2)}
    
    OUTPUT TEMPLATE:
    {json.dumps(target_schema, indent=2)}
    
    RULES:
    1. STRICT SCHEMA MATCH: Output ONLY a valid JSON object exactly matching the TEMPLATE structure. Do not flatten objects.
    2. NORMALIZATION: Dates as DD/MM/YYYY. Names in Title Case. PAN uppercase no spaces.
    3. CHECKBOXES & MULTIPLE CHOICE: For boolean fields, output true/false. For multiple-choice fields (e.g. ☑ Option A, ☐ Option B), extract ONLY the checked option text (the one with ☑ or [x]), entirely ignoring unchecked ones.
    4. DEPENDENCY LOGIC: If a boolean field (e.g. Hospitalization) is false, leave its dependent details strictly null. Do not hallucinate.
    5. INDIAN PREFIXES: S/O, D/O -> FatherName. W/O, H/O -> SpouseName. C/O -> GuardianName.
    6. CONFIDENCE: Set `ocr_confidence` (0-100) using the source OCR confidence. Set `extraction_confidence` (0.0-1.0) based on extraction certainty.
    """
    
    response = model.generate_content(prompt, generation_config=generation_config)
    
    try:
        return json.loads(response.text.strip())
    except Exception as e:
        return {"error": f"Failed to parse Gemini output: {str(e)}", "raw_output": response.text}
