import os
import json
import logging
import re
from typing import Dict, Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)


class LLMService:
    """
    Unified LLM Router (Upgraded to Hugging Face):
    - route_to_gemini(): Legacy method name. Now routes JSON-enforced reasoning tasks to HF.
    - route_to_local(): Legacy method name. Now routes text summarization tasks to HF.
    """

    def __init__(self, redis_client=None):
        self.redis = redis_client
        self.cache_ttl = 86400 * 30  # 30 days
        self.mode = os.environ.get("LLM_MODE", "enabled").lower()

        # Track if API fails repeatedly (e.g., rate limits)
        self._api_exhausted: dict = {}  # {model_name: bool}

        # Gemini Fallback Config
        self.gemini_model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def _get_fallback_llm(self, temperature=0.0):
        default_keys = (
            "gemini api key,"
            "gemini api key,"
            "gemini api key,"
            "gemini api key"
        )
        keys_str = os.environ.get("GEMINI_API_KEYS", os.environ.get("GEMINI_API_KEY", default_keys))
        keys = [k.strip() for k in keys_str.split(",") if k.strip()]
        for idx in range(1, 10):
            k = os.environ.get(f"GEMINI_API_KEY_{idx}")
            if k and k.strip() and k.strip() not in keys:
                keys.append(k.strip())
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
            for key in keys if key.strip()
        ]

        try:
            from langchain_groq import ChatGroq
            groq_keys = []
            for i in range(1, 10):
                gk = os.environ.get(f"GROQ_API_KEY_{i}")
                if gk and gk.strip():
                    groq_keys.append(gk.strip())
            gk_single = os.environ.get("GROQ_API_KEY")
            if gk_single and gk_single.strip() and gk_single.strip() not in groq_keys:
                groq_keys.append(gk_single.strip())
            for gk in groq_keys:
                llms.append(
                    ChatGroq(
                        model_name=os.environ.get("POLICY_LLM_MODEL", "llama-3.1-8b-instant"),
                        groq_api_key=gk,
                        temperature=temperature,
                        max_retries=1,
                    )
                )
        except Exception:
            pass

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

    def _extract_robust_json(self, text: str) -> dict:
        """
        Aggressively hunts for a JSON object inside the LLM response,
        ignoring any conversational preambles or markdown formatting.
        """
        text = text.strip()
        
        # 1. Try a direct parse first
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 2. Strip markdown blocks if present and try again
        clean_text = text
        if "```json" in clean_text:
            clean_text = clean_text.split("```json")[1].split("```")[0].strip()
            try:
                return json.loads(clean_text)
            except json.JSONDecodeError:
                pass
                
        if "```" in clean_text:
            clean_text = clean_text.split("```")[1].split("```")[0].strip()
            try:
                return json.loads(clean_text)
            except json.JSONDecodeError:
                pass

        # 3. Aggressive Regex Extraction: Find the outermost { }
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
                
        raise ValueError(f"Could not locate valid JSON structure in LLM response. Raw output: {text[:200]}...")

    def route_to_gemini(self, prompt: str, enforce_json: bool = True) -> Optional[Dict[str, Any]]:
        """
        Routes to Gemini Flash with multi-key fallback rotation.
        If enforce_json=True, it aggressively extracts and parses the JSON.
        """
        if self.mode == "disabled":
            logger.info("[LLMService] LLM_MODE is disabled. Skipping LLM call.")
            return None

        cache_key = f"llm:gemini:json:{hash(prompt)}"
        cached = self._cache_get(cache_key)
        if cached:
            try:
                return json.loads(cached) if enforce_json else cached
            except json.JSONDecodeError:
                pass

        try:
            if enforce_json and "json" not in prompt.lower():
                prompt += "\n\nCRITICAL: You must respond ONLY in valid JSON format. Do not add conversational text."

            llm = self._get_fallback_llm(temperature=0.0)
            response = llm.invoke([HumanMessage(content=prompt)])
            text_response = response.content.strip()

            if enforce_json:
                result = self._extract_robust_json(text_response)
                self._cache_set(cache_key, json.dumps(result))
                return result
            else:
                self._cache_set(cache_key, text_response)
                return text_response

        except Exception as e:
            err_str = str(e)
            print(f"DEBUG: Exception in route_to_gemini (Gemini): {err_str}")
            logger.error(f"[LLMService] Gemini API call failed across all fallback keys: {e}")
            try:
                from api.vertex_ai_client import generate_text_vertexai
                logger.info("[LLMService] Routing to Vertex AI fallback.")
                vertex_text = generate_text_vertexai(prompt)
                if enforce_json:
                    result = self._extract_robust_json(vertex_text)
                    self._cache_set(cache_key, json.dumps(result))
                    return result
                else:
                    self._cache_set(cache_key, vertex_text)
                    return vertex_text
            except Exception as vertex_e:
                logger.error(f"[LLMService] Vertex AI fallback also failed: {vertex_e}")
            return None

    def route_to_local(self, prompt: str) -> Optional[str]:
        """
        Routes to Gemini Flash for fast text summarization with multi-key fallback.
        """
        if self.mode == "disabled":
            logger.info("[LLMService] LLM_MODE is disabled. Skipping Local LLM call.")
            return None

        cache_key = f"llm:gemini:text:{hash(prompt)}"
        cached = self._cache_get(cache_key)
        if cached:
            return cached

        try:
            llm = self._get_fallback_llm(temperature=0.3)
            response = llm.invoke([HumanMessage(content=prompt)])
            text_response = response.content.strip()
            
            self._cache_set(cache_key, text_response)
            return text_response
        except Exception as e:
            logger.error(f"[LLMService] Gemini text call failed across all fallback keys: {e}")
            try:
                from api.vertex_ai_client import generate_text_vertexai
                logger.info("[LLMService] Routing to Vertex AI fallback.")
                vertex_text = generate_text_vertexai(prompt)
                self._cache_set(cache_key, vertex_text)
                return vertex_text
            except Exception as vertex_e:
                logger.error(f"[LLMService] Vertex AI fallback also failed: {vertex_e}")
            return None

    def route_to_fast_llm(self, prompt: str, enforce_json: bool = False) -> Optional[Any]:
        """
        Fast LLM routing with automatic multi-key fallback across Gemini and Groq.
        Calls route_to_gemini if enforce_json is True, otherwise route_to_local.
        """
        if enforce_json:
            return self.route_to_gemini(prompt, enforce_json=True)
        return self.route_to_local(prompt)