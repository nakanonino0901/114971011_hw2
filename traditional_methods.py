import numpy as np
import jieba
import math
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import Counter

# --- 測試資料 (全作業共用) ---
DOCUMENTS = [
    "人工智慧正在改變世界,機器學習是其核心技術",
    "深度學習推動了人工智慧的發展,特別是在圖像識別領域",
    "今天天氣很好,適合出去運動",
    "機器學習和深度學習都是人工智慧的重要分支",
    "運動有益健康,每天都應該保持運動習慣"
]

TEST_TEXTS = [
    "這家餐廳的牛肉麵真的太好吃了,湯頭濃郁,麵條Q彈,下次一定再來!",
    "最新的AI技術突破讓人驚艷,深度學習模型的表現越來越好",
    "這部電影劇情空洞,演技糟糕,完全是浪費時間",
    "每天慢跑5公里,配合適當的重訓,體能進步很多"
]

ARTICLE = (
    "人工智慧(AI)的發展正在深刻改變我們的生活方式。從早上起床時的智慧鬧鐘, "
    "到通勤時的路線規劃,再到工作中的各種輔助工具,AI無處不在。"
    "在醫療領域,AI協助醫生進行疾病診斷,提高了診斷的準確率和效率。透過分析 "
    "大量的醫療影像和病歷資料,AI能夠發現人眼容易忽略的細節,為患者提供更好 "
    "的治療方案。"
    "教育方面,AI個人化學習系統能夠根據每個學生的學習進度和特點,提供客製化 "
    "的教學內容。這種因材施教的方式,讓學習變得更加高效和有趣。"
    "然而,AI的快速發展也帶來了一些挑戰。首先是就業問題,許多傳統工作可能會 "
    "被AI取代。其次是隱私和安全問題,AI系統需要大量數據來訓練,如何保護個人 "
    "隱私成為重要議題。最後是倫理問題,AI的決策過程往往缺乏透明度,可能會產 "
    "生偏見或歧視。"
    "面對這些挑戰,我們需要在推動AI發展的同時,建立相應的法律法規和倫理準則。 "
    "只有這樣,才能確保AI技術真正為人類福祉服務,創造一個更美好的未來。"
)

STOP_WORDS = set([
    '的', '了', '在', '是', '我', '有', '和', '就', '不', '也', '很', '人', '到', '都', '', '一個', '上',
    '說', '要', '去', '你們', '我們', '他們', '她們', '它', '這', '那', '個', '之', '所', '為'
])

def tokenize(text):
    """使用 jieba 精確模式分詞並移除停用詞"""
    return [word for word in jieba.cut(text, cut_all=False) if word.strip() and word not in STOP_WORDS]

# --- A-1: TF-IDF 文本相似度計算 ---

def calculate_tf(word_dict, total_words):
    """計算詞頻 (Term Frequency)"""
    tf_dict = {}
    for word, count in word_dict.items():
        tf_dict[word] = count / total_words
    return tf_dict

def calculate_idf(documents, word):
    """計算逆文件頻率 (Inverse Document Frequency)"""
    N = len(documents)
    df = sum(1 for doc in documents if word in doc)
    idf = math.log(N / (df)) if df > 0 else 0
    return idf

def calculate_tf_idf_manual(documents):
    """手動計算整個文檔集合的 TF-IDF"""
    tokenized_docs = [tokenize(doc) for doc in documents]
    word_dicts = [Counter(doc_tokens) for doc_tokens in tokenized_docs]
    total_words_in_docs = [sum(wd.values()) for wd in word_dicts]
    all_words = sorted(list(set(w for doc in tokenized_docs for w in doc)))
    
    tf_idf_matrix = []
    for i, doc_word_dict in enumerate(word_dicts):
        doc_tf_idf = {}
        doc_tf = calculate_tf(doc_word_dict, total_words_in_docs[i])
        for word in all_words:
            idf = calculate_idf(tokenized_docs, word)
            tf = doc_tf.get(word, 0)
            doc_tf_idf[word] = tf * idf
        tf_idf_matrix.append([doc_tf_idf.get(word, 0) for word in all_words])
        
    return np.array(tf_idf_matrix), all_words

def sklearn_similarity(documents):
    """使用 scikit-learn 實作 TF-IDF 並計算相似度"""
    def jieba_tokenizer(text):
        return tokenize(text)
    
    vectorizer = TfidfVectorizer(tokenizer=jieba_tokenizer, lowercase=False)
    tfidf_matrix = vectorizer.fit_transform(documents)
    return cosine_similarity(tfidf_matrix)

# --- A-2: 基於規則的文本分類 ---

class RuleBasedSentimentClassifier:
    def __init__(self):
        self.positive_words = ['好','棒','優秀','喜歡','推薦','滿意','開心','值得','精彩','完美']
        self.negative_words = ['差','糟','失望','討厭','不推薦','浪費','無聊','爛','糟糕','差勁']
        self.negation_words = ['不','沒','無','非','別']
        self.degree_words = {'很': 1.5, '非常': 2.0, '太': 1.8} 

    def classify(self, text):
        tokens = tokenize(text)
        score = 0
        for i, word in enumerate(tokens):
            weight = 1.0
            if word in self.degree_words: weight = self.degree_words[word]
            
            is_negated = False
            if i > 0 and tokens[i-1] in self.negation_words: is_negated = True
            
            if word in self.positive_words:
                score += weight * (-1.5 if is_negated else 1)
            elif word in self.negative_words:
                score += weight * (1.5 if is_negated else -1)
        
        if score > 0.5: return "正面"
        elif score < -0.5: return "負面"
        else: return "中性"

class TopicClassifier:
    def __init__(self):
        self.topic_keywords = {
            '科技': ['AI','人工智慧','電腦','軟體','程式','演算法','深度學習','機器學習'],
            '運動': ['運動','健身','跑步','游泳','球類','比賽','慢跑','重訓'],
            '美食': ['吃','食物','餐廳','美味','料理','烹飪','牛肉麵','湯頭'],
            '旅遊': ['旅行','景點','飯店','機票','觀光','度假']
        }

    def classify(self, text):
        tokens = tokenize(text)
        topic_scores = {topic: 0 for topic in self.topic_keywords}
        for word in tokens:
            for topic, keywords in self.topic_keywords.items():
                if word in keywords: topic_scores[topic] += 1
        
        if not any(topic_scores.values()): return "其他"
        return max(topic_scores, key=topic_scores.get)

# --- A-3: 統計式自動摘要 ---

class StatisticalSummarizer:
    def __init__(self):
        self.stop_words = STOP_WORDS
        
    def get_sentence_list(self, text):
        sentences = []
        import re
        # 簡單分句
        sentences = re.split(r'[。！？\n]', text)
        return [s.strip() for s in sentences if s.strip()]

    def sentence_score(self, sentence, word_freq, total_sentences, index):
        score = 0
        tokens = tokenize(sentence)
        if not tokens: return 0
        
        for word in tokens:
            if word_freq.get(word, 0) > 2: score += word_freq[word]
        
        if index == 0 or index == total_sentences - 1: score *= 1.5
        if 8 <= len(tokens) <= 20: score *= 1.1
        if any(char.isdigit() for char in sentence): score *= 1.1
            
        return score / len(tokens)

    def summarize(self, text, ratio=0.3):
        sentences = self.get_sentence_list(text)
        all_tokens = [t for s in sentences for t in tokenize(s)]
        word_freq = Counter(all_tokens)
        
        scores = {}
        for i, s in enumerate(sentences):
            scores[s] = self.sentence_score(s, word_freq, len(sentences), i)
        
        n = max(1, int(len(sentences) * ratio))
        selected = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
        selected_content = [x[0] for x in selected]
        
        summary = [s for s in sentences if s in selected_content]
        return "\n".join(summary)