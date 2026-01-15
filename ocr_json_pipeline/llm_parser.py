"""Local LLM-based post-processing using Ollama."""
import json
import requests


class LocalLLMParser:
    def __init__(self, model="qwen2:0.5b", base_url="http://localhost:11434"):
        self.model = model
        self.base_url = base_url
    
    def _call_ollama(self, prompt):
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.1}
                },
                timeout=120
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as e:
            return f"Error: {e}"
    
    def structure_document(self, raw_text):
        prompt = f'''Extract table from this text. Return ONLY JSON.

TEXT: {raw_text}

Format: {{"headers": ["col1", "col2"], "rows": [["val1", "val2"]]}}

JSON:'''

        result = self._call_ollama(prompt)
        
        try:
            start = result.find('{')
            end = result.rfind('}') + 1
            if start != -1 and end > start:
                return json.loads(result[start:end])
        except:
            pass
        
        return {"raw": result}


def get_llm_parser(model="qwen2:0.5b"):
    return LocalLLMParser(model=model)
