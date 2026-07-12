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
    
    prompt = f"""
    You are an expert document data extraction engine.
    Extract structured data from the provided Google Cloud Document AI output.
    
    DOCUMENT TEXT:
    {text_content}
    
    CONFIDENCE MAP (Word|Confidence):
    {conf_text}
    
    OUTPUT TEMPLATE:
    {json.dumps(target_schema, indent=2)}
    
    RULES:
    1. STRICT SCHEMA MATCH: Output ONLY a valid JSON object exactly matching the TEMPLATE structure. Do not flatten objects.
    2. VALUE NORMALIZATION: 
       - Dates: always output as DD/MM/YYYY. If only month/year visible, output MM/YYYY.
       - Phone numbers: strip spaces and dashes, keep country code if present.
       - Names: Title Case. Remove extra spaces.
       - Boolean fields (Yes/No, checkboxes): output as true/false.
       - Enum/checkbox fields: output the selected option label exactly as listed in the schema/options.
       - PAN: uppercase, no spaces.
       - Pincode: 6 digits as string, no spaces.
       - Aadhaar: output masked if masked in source (XXXX XXXX 1234 format).
    3. CHECKBOXES & MULTIPLE CHOICE: For boolean fields, output true/false. For multiple-choice fields (e.g. ☑ Option A, ☐ Option B), extract ONLY the checked option text (the one with ☑ or [x]), entirely ignoring unchecked ones.
    4. DEPENDENCY LOGIC: If a boolean field (e.g. Hospitalization) is false, leave its dependent details strictly null. Do not hallucinate.
    5. INDIAN PREFIXES: S/O, D/O -> FatherName. W/O, H/O -> SpouseName. C/O -> GuardianName.
    6. CONFIDENCE MATH: Set `ocr_confidence` (0-100) by looking up the extracted words in the CONFIDENCE MAP (formatted as Word|Confidence) to find their exact OCR confidence. If the value is not found, set it to 0. If the value is found but OCR confidence is missing, set it to 50. Set `extraction_confidence` (0.0-1.0) based on extraction certainty, default to 0.0 if not found, or 0.5 if missing. NEVER use null for confidence scores!
    7. UNMAPPED FIELDS: Populate the "UnmappedFields" array with any important information present in the document that does not map to any schema field. Each entry must follow this exact structure:
       {{"key": "Descriptive Name", "value": "Extracted Value", "ocr_confidence": 100, "extraction_confidence": 1.0, "source_text": "raw string", "reason": "why it didn't map"}}
       Do NOT add these extra fields to "LowConfidenceFields" under any circumstances. Add extra unmapped fields to "UnmappedFields" only.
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

