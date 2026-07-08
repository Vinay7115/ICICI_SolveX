import os
import json
from typing import Dict, Any, List
from google.api_core.client_options import ClientOptions
from google.cloud import documentai

def process_document_inline(file_bytes: bytes, mime_type: str = "application/pdf") -> Dict[str, Any]:
    project_id = os.getenv("GCP_PROJECT_ID")
    location = os.getenv("GCP_LOCATION", "us")
    processor_id = os.getenv("DOCAI_PROCESSOR_ID")

    if not project_id or not processor_id:
        raise ValueError("GCP_PROJECT_ID or DOCAI_PROCESSOR_ID is missing in environment variables.")

    opts = ClientOptions(api_endpoint=f"{location}-documentai.googleapis.com")
    client = documentai.DocumentProcessorServiceClient(client_options=opts)
    name = client.processor_path(project_id, location, processor_id)

    raw_document = documentai.RawDocument(content=file_bytes, mime_type=mime_type)
    request = documentai.ProcessRequest(name=name, raw_document=raw_document)
    
    response = client.process_document(request=request)
    document = response.document
    
    text = document.text
    form_fields = []
    
    for page in document.pages:
        for form_field in page.form_fields:
            def get_text(layout):
                if not layout or not layout.text_anchor: return ""
                response = ""
                for segment in layout.text_anchor.text_segments:
                    start_index = int(segment.start_index)
                    end_index = int(segment.end_index)
                    response += text[start_index:end_index]
                return response.strip()

            field_name = get_text(form_field.field_name)
            field_value = get_text(form_field.field_value)
            
            form_fields.append({
                "field_name": field_name,
                "field_value": field_value,
                "confidence": round(form_field.field_value.confidence, 2) if form_field.field_value else 0.0
            })

    # Also capture generic entities if present (Enterprise OCR puts checkboxes here sometimes)
    entities = []
    for entity in document.entities:
        entities.append({
            "type": entity.type_,
            "mention_text": entity.mention_text,
            "confidence": round(entity.confidence, 2)
        })
    
    return {
        "text": text,
        "form_fields": form_fields,
        "entities": entities,
        "page_count": len(document.pages)
    }
