import os
import json
import logging
import requests
from typing import Dict, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)


class LLMService:
    """
    Hybrid LLM Router:
    - route_to_gemini(): Handles JSON-enforced reasoning tasks using Google Vertex AI
    - route_to_fast_llm(): Handles fast text summarization tasks using Groq (fallback to HuggingFace)
    """

    def __init__(self, redis_client=None):
        self.redis = redis_client
        self.cache_ttl = 86400 * 30  # 30 days
        self.mode = os.environ.get("LLM_MODE", "disabled").lower()

        # Track if daily Gemini quota is exhausted per model — switching models resets it
        self._gemini_quota_exhausted: dict = {}  # {model_name: bool}

        # Gemini Config (Vertex AI)
        self.gemini_model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

        # Fast LLM Config (Groq/HF)
        self.groq_model = os.environ.get("GROQ_MODEL_EXTRACT", "llama-3.1-8b-instant")
        self.hf_model = os.environ.get("HUGGINGFACE_MODEL", "Qwen/Qwen2.5-72B-Instruct")
        
    def _get_fallback_llm(self, temperature=0.0):
        default_keys = (
            "gemini api key,"
            "gemini api key,"
            "gemini api key,"
            "gemini api key"
        )
        keys_str = os.environ.get("GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", default_keys))
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        if not keys:
            keys = [default_keys.split(",")[0]]
            
        llms = [
            ChatGoogleGenerativeAI(
                model=self.gemini_model_name,
                google_api_key=key,
                temperature=temperature,
                max_tokens=8192,
                max_retries=1,
            )
            for key in keys
        ]
        if len(llms) > 1:
            return llms[0].with_fallbacks(llms[1:])
        return llms[0]
    
    def _cache_get(self, key: str) -> Optional[str]:
        if not self.redis:
            return None
        try:
            val = self.redis.get(key)
            return val.decode('utf-8') if val else None
        except Exception as e:
            logger.warning(f"[LLMService] Redis GET failed: {e}")
            return None

    def _cache_set(self, key: str, value: str):
        if not self.redis:
            return
        try:
            self.redis.setex(self.cache_ttl, value)
        except Exception as e:
            logger.warning(f"[LLMService] Redis SET failed: {e}")

    def route_to_gemini(self, prompt: str, enforce_json: bool = True) -> Optional[Dict[str, Any]]:
        """
        Sends prompt to Gemini Flash.
        If enforce_json=True, it expects a JSON output and parses it.
        Gracefully returns None if API fails, letting callers use their algorithmic fallback.
        """
        if self.mode == "disabled":
            logger.info("[LLMService] LLM_MODE is disabled. Skipping Gemini call.")
            print("DEBUG: LLM_MODE is disabled. Skipping Gemini call.")
            return None

        # If daily quota already hit for this model, skip immediately
        if self._gemini_quota_exhausted.get(self.gemini_model_name, False):
            logger.info("[LLMService] Gemini daily quota exhausted for %s — skipping. Math fallback active.", self.gemini_model_name)
            print(f"DEBUG: _gemini_quota_exhausted is True for {self.gemini_model_name}")
            return None

        cache_key = f"llm:gemini:v1:{hash(prompt)}"
        cached = self._cache_get(cache_key)
        if cached:
            try:
                return json.loads(cached) if enforce_json else cached
            except json.JSONDecodeError:
                pass

        try:
            import vertexai
            from vertexai.generative_models import GenerativeModel, GenerationConfig
            
            project_id = os.environ.get("GCP_PROJECT_ID")
            location = os.environ.get("GCP_LOCATION", "us-central1")
            
            if project_id:
                vertexai.init(project=project_id, location=location)
                
            model = GenerativeModel(self.gemini_model_name)
            generation_config = GenerationConfig(
                response_mime_type="application/json" if enforce_json else "text/plain",
                temperature=0.0,
            )
            
            response = model.generate_content(
                prompt,
                generation_config=generation_config
            )
            text_response = response.text.strip()

            if enforce_json:
                # Gemini sometimes still wraps response in ```json ... ``` even with application/json
                if text_response.startswith("```json"):
                    text_response = text_response[7:]
                if text_response.startswith("```"):
                    text_response = text_response[3:]
                if text_response.endswith("```"):
                    text_response = text_response[:-3]
                text_response = text_response.strip()

                result = json.loads(text_response)
                self._cache_set(cache_key, json.dumps(result))
                return result
            else:
                self._cache_set(cache_key, text_response)
                return text_response

        except Exception as e:
            err_str = str(e)
            print(f"DEBUG: Exception in route_to_gemini: {err_str}")
            # Detect daily quota exhaustion — stop ALL further Gemini calls this session
            if "GenerateRequestsPerDayPerProjectPerModel" in err_str or (
                "429" in err_str and "day" in err_str.lower()
            ):
                self._gemini_quota_exhausted[self.gemini_model_name] = True
                logger.warning(
                    "[LLMService] *** Gemini DAILY quota exhausted for %s. "
                    "All further Gemini calls for this model skipped. Math/rule engine handles all decisions. ***",
                    self.gemini_model_name
                )
                print(f"DEBUG: Quota exhausted flagged for {self.gemini_model_name}")
            else:
                logger.error(f"[LLMService] Gemini API call failed: {e}")
                print(f"DEBUG: Gemini API call failed: {e}")
            return None

    def route_to_fast_llm(self, prompt: str) -> Optional[str]:
        """
        Sends prompt to fast cloud LLM (Groq) with fallback to HuggingFace.
        Gracefully returns None if all endpoints fail.
        """
        if self.mode == "disabled":
            logger.info("[LLMService] LLM_MODE is disabled. Skipping fast LLM call.")
            return None

        cache_key = f"llm:fast:v1:{hash(prompt)}"
        cached = self._cache_get(cache_key)
        if cached:
            return cached
            
        from openai import OpenAI

        # 1. Try Groq First
        groq_key = os.environ.get("GROQ_API_KEY")
        if groq_key:
            try:
                client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=groq_key)
                response = client.chat.completions.create(
                    model=self.groq_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3
                )
                text_response = response.choices[0].message.content.strip()
                self._cache_set(cache_key, text_response)
                return text_response
            except Exception as e:
                logger.warning(f"[LLMService] Groq fast LLM failed, falling back to HuggingFace: {e}")
                
        # 2. Try HuggingFace Fallback
        hf_key = os.environ.get("HUGGINGFACE_API_KEY")
        if hf_key:
            try:
                client = OpenAI(base_url="https://router.huggingface.co/v1", api_key=hf_key)
                response = client.chat.completions.create(
                    model=self.hf_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3
                )
                text_response = response.choices[0].message.content.strip()
                self._cache_set(cache_key, text_response)
                return text_response
            except Exception as e:
                logger.error(f"[LLMService] HuggingFace fast LLM fallback failed: {e}")
                
        logger.error("[LLMService] All fast LLM endpoints failed or no API keys configured.")
        return None
