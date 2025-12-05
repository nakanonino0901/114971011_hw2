import google.generativeai as genai
from google.api_core import exceptions
import json
import time
import re

# --- 讀取 API Key ---
try:
    from config import api_key
    API_KEY = api_key
except ImportError:
    print("錯誤: 找不到 config.py 或 api_key 變數。")
    API_KEY = None

# 使用 Gemini 2.5 Flash
MODEL_NAME = "gemini-2.5-flash"

class GeminiAgent:
    def __init__(self, api_key):
        if not api_key:
            raise ValueError("API Key 未設定")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(MODEL_NAME)
        self.cache = {} 

    def _call_api_with_retry(self, prompt, max_attempts=3):
        if prompt in self.cache: return self.cache[prompt]

        for i in range(max_attempts):
            try:
                response = self.model.generate_content(
                    prompt,
                    generation_config=genai.types.GenerationConfig(temperature=0.0)
                )
                result = response.text
                self.cache[prompt] = result
                return result
            except exceptions.ResourceExhausted:
                time.sleep(5)
            except Exception as e:
                print(f"API Error ({i+1}): {e}")
                if i == max_attempts - 1: raise e
                time.sleep(2**i)
        return ""

# --- B-1: 語意相似度 ---
def ai_similarity(text1, text2, agent):
    prompt = f"""請評估以下兩段文字的語意相似度 (0-100的整數)。
    文字1: {text1}
    文字2: {text2}
    只回答數字:"""
    try:
        res = agent._call_api_with_retry(prompt)
        nums = re.findall(r'\d+', res)
        return int(nums[0]) if nums else 0
    except: return -1

# --- B-2: 文本分類 ---
def ai_classify(text, agent):
    topic_list = ['科技', '運動', '美食', '旅遊', '其他']
    prompt = f"""請分析文本並輸出 JSON 格式 (keys: sentiment, topic, confidence)。
    文本: {text}
    主題選項: {', '.join(topic_list)}
    情感: 正面/負面/中性
    只輸出純 JSON 字串:"""
    
    try:
        res = agent._call_api_with_retry(prompt)
        # 清理 markdown
        clean = res.replace("```json", "").replace("```", "").strip()
        return json.loads(clean)
    except Exception as e:
        return {"error": str(e)}

# --- B-3: 自動摘要 ---
def ai_summarize(text, max_length, agent):
    prompt = f"""請對以下文章進行摘要，長度限制 {max_length} 字以內：
    {text}
    直接輸出摘要:"""
    try:
        return agent._call_api_with_retry(prompt).strip()
    except: return "Summary Error"