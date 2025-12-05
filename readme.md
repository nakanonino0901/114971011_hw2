# NLP 作業 2：傳統 NLP vs 現代 AI

本專案實作了傳統文本處理方法 (TF-IDF, 規則分類, 統計摘要) 與現代 AI 方法 (Gemini-2.5-flash) 的比較。

## 檔案結構
- `traditional_methods.py`: Part A 傳統方法實作
- `modern_methods.py`: Part B 現代 AI 方法實作 (使用 Google Gemini API)
- `comparison.py`: Part C 比較腳本，執行後會產生所有結果
- `config.py`: 存放 API Key 的設定檔
- `results/`: 存放所有輸出結果 (圖表、CSV、JSON、TXT)

## 環境安裝
請使用以下指令安裝必要套件：
```bash
pip install -r requirements.txt