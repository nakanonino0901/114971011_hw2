import time
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 引用另外兩個檔案的內容
from traditional_methods import (
    sklearn_similarity, RuleBasedSentimentClassifier, TopicClassifier, StatisticalSummarizer, 
    DOCUMENTS, TEST_TEXTS, ARTICLE
)
from modern_methods import (
    GeminiAgent, ai_similarity, ai_classify, ai_summarize, API_KEY, MODEL_NAME
)

# 設定中文字型 (避免 matplotlib 亂碼，若無對應字型可依環境調整)
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

def measure_time(func, *args, **kwargs):
    start = time.time()
    res = func(*args, **kwargs)
    return time.time() - start, res

def main():
    print(f"=== 開始執行比較分析 (Model: {MODEL_NAME}) ===")
    
    # 確保 results 資料夾存在
    if not os.path.exists("results"):
        os.makedirs("results")

    # 初始化 Agent
    try:
        agent = GeminiAgent(API_KEY)
        print("Gemini Agent 初始化成功")
    except Exception as e:
        print(f"Gemini Agent 初始化失敗: {e}")
        agent = None

    metrics = {"Similarity": {}, "Classification": {}, "Summarization": {}}

    # ==========================================
    # 1. 相似度比較與視覺化 (產生 .png)
    # ==========================================
    print("\n[1] 正在測試相似度並繪製熱力圖...")
    t_tfidf, sim_matrix = measure_time(sklearn_similarity, DOCUMENTS)
    metrics["Similarity"]["Traditional_Time"] = f"{t_tfidf:.4f}s"
    
    # 繪製並儲存 Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(sim_matrix, annot=True, cmap='coolwarm', fmt='.2f', 
                xticklabels=[f"Doc {i+1}" for i in range(len(DOCUMENTS))],
                yticklabels=[f"Doc {i+1}" for i in range(len(DOCUMENTS))])
    plt.title("TF-IDF Cosine Similarity Matrix")
    plt.tight_layout()
    plt.savefig("results/tfidf_similarity_matrix.png") # 儲存圖片
    plt.close()
    print("已儲存: results/tfidf_similarity_matrix.png")
    
    if agent:
        t_ai, val = measure_time(ai_similarity, DOCUMENTS[0], DOCUMENTS[1], agent)
        metrics["Similarity"]["AI_Time"] = f"{t_ai:.4f}s"
        metrics["Similarity"]["AI_Score_Example"] = val

    # ==========================================
    # 2. 分類比較與結果儲存 (產生 .csv)
    # ==========================================
    print("\n[2] 正在測試文本分類並儲存 CSV...")
    rule_s = RuleBasedSentimentClassifier()
    rule_t = TopicClassifier()
    
    # 傳統方法預測
    t_rule, _ = measure_time(lambda: [rule_s.classify(t) for t in TEST_TEXTS])
    rule_sentiments = [rule_s.classify(t) for t in TEST_TEXTS]
    rule_topics = [rule_t.classify(t) for t in TEST_TEXTS]
    metrics["Classification"]["Traditional_Time"] = f"{t_rule:.4f}s"
    
    # AI 方法預測
    ai_sentiments = []
    ai_topics = []
    ai_confidences = []
    
    if agent:
        start_time = time.time()
        for text in TEST_TEXTS:
            res = ai_classify(text, agent)
            ai_sentiments.append(res.get('sentiment', 'Error'))
            ai_topics.append(res.get('topic', 'Error'))
            ai_confidences.append(res.get('confidence', 0))
        metrics["Classification"]["AI_Time"] = f"{time.time() - start_time:.4f}s"
    else:
        ai_sentiments = ["N/A"] * len(TEST_TEXTS)
        ai_topics = ["N/A"] * len(TEST_TEXTS)
        ai_confidences = ["N/A"] * len(TEST_TEXTS)

    # 建立 DataFrame 並儲存
    df = pd.DataFrame({
        'Text': TEST_TEXTS,
        'Rule_Sentiment': rule_sentiments,
        'Rule_Topic': rule_topics,
        'AI_Sentiment': ai_sentiments,
        'AI_Topic': ai_topics,
        'AI_Confidence': ai_confidences
    })
    df.to_csv("results/classification_results.csv", index=False, encoding='utf-8-sig') # 儲存 CSV
    print("已儲存: results/classification_results.csv")

    # ==========================================
    # 3. 摘要比較與文字檔輸出 (產生 .txt)
    # ==========================================
    print("\n[3] 正在測試自動摘要並儲存 TXT...")
    stat_sum = StatisticalSummarizer()
    t_stat, trad_summary = measure_time(stat_sum.summarize, ARTICLE, ratio=0.3)
    metrics["Summarization"]["Traditional_Time"] = f"{t_stat:.4f}s"
    
    ai_summary_text = "N/A"
    if agent:
        t_ai, ai_summary_text = measure_time(ai_summarize, ARTICLE, 100, agent)
        metrics["Summarization"]["AI_Time"] = f"{t_ai:.4f}s"

    # 儲存摘要比較文字檔
    with open("results/summarization_comparison.txt", "w", encoding="utf-8") as f:
        f.write(f"=== 原始文章 ({len(ARTICLE)}字) ===\n")
        f.write(ARTICLE + "\n\n")
        f.write(f"=== 傳統統計摘要 ({len(trad_summary)}字) ===\n")
        f.write(trad_summary + "\n\n")
        f.write(f"=== AI 自動摘要 ({len(ai_summary_text)}字) ===\n")
        f.write(ai_summary_text + "\n")
    print("已儲存: results/summarization_comparison.txt")

    # ==========================================
    # 4. 儲存效能指標
    # ==========================================
    with open("results/performance_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=4)
    print("已儲存: results/performance_metrics.json")
    
    print("\n=== 所有任務執行完成 ===")

if __name__ == "__main__":
    main()