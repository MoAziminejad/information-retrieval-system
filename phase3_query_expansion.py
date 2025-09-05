import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from phase2_retrieval_models import TFIDFRetriever
from phase1_inverted_index import InvertedIndex
from utils import preprocess_text

class RocchioQueryExpansion:
    def __init__(self, inverted_index, alpha=1.0, beta=0.75, gamma=0.15, top_k_fb=10):
        self.index = inverted_index
        self.alpha = alpha  # وزن پرس‌وجوی اصلی
        self.beta = beta    # وزن اسناد مرتبط
        self.gamma = gamma  # وزن اسناد نامرتبط
        self.top_k_fb = top_k_fb  # تعداد اسناد برای بازخورد
        
        # ایجاد یک TF-IDF vectorizer برای نمایش برداری
        self.vectorizer = TfidfVectorizer(
            tokenizer=preprocess_text,
            token_pattern=None,
            lowercase=False
        )
        
        # آموزش vectorizer بر روی کل مجموعه اسناد
        all_docs = [' '.join(preprocess_text(text)) for text in self.index.doc_lengths.keys()]
        self.vectorizer.fit(all_docs)
    
    def expand_query(self, original_query, relevant_docs, non_relevant_docs):
        """گسترش پرس‌وجو با استفاده از الگوریتم Rocchio"""
        # تبدیل پرس‌وجو به بردار
        query_vec = self.vectorizer.transform([original_query]).toarray()[0]
        
        # محاسبه بردار میانگین اسناد مرتبط
        rel_vec = np.zeros_like(query_vec)
        if relevant_docs:
            rel_doc_texts = [' '.join(preprocess_text(doc)) for doc in relevant_docs]
            rel_vec = np.mean(self.vectorizer.transform(rel_doc_texts).toarray(), axis=0)
        
        # محاسبه بردار میانگین اسناد نامرتبط
        non_rel_vec = np.zeros_like(query_vec)
        if non_relevant_docs:
            non_rel_doc_texts = [' '.join(preprocess_text(doc)) for doc in non_relevant_docs]
            non_rel_vec = np.mean(self.vectorizer.transform(non_rel_doc_texts).toarray(), axis=0)
        
        # محاسبه پرس‌وجوی جدید
        new_query_vec = (self.alpha * query_vec + 
                         self.beta * rel_vec - 
                         self.gamma * non_rel_vec)
        
        # تبدیل بردار به واژه‌های مهم
        feature_names = self.vectorizer.get_feature_names_out()
        top_terms = [feature_names[i] for i in np.argsort(new_query_vec)[-5:][::-1]]
        
        # ساخت پرس‌وجوی گسترش یافته
        expanded_query = original_query + ' ' + ' '.join(top_terms)
        return expanded_query.strip()
    
    def pseudo_relevance_feedback(self, query, retriever, top_k=10):
        """بازخورد شبه مرتبط با استفاده از مدل بازیابی"""
        # بازیابی نتایج اولیه
        initial_results = retriever.rank_documents(query, top_k=self.top_k_fb)
        relevant_docs = [doc_id for doc_id, _ in initial_results[:self.top_k_fb//2]]
        
        # در این پیاده‌سازی ساده، فرض می‌کنیم اسناد نامرتبط نداریم
        non_relevant_docs = []
        
        # گسترش پرس‌وجو
        expanded_query = self.expand_query(query, relevant_docs, non_relevant_docs)
        
        # بازیابی نتایج جدید با پرس‌وجوی گسترش یافته
        final_results = retriever.rank_documents(expanded_query, top_k=top_k)
        return expanded_query, final_results

def main():
    print("بارگذاری شاخص معکوس...")
    inverted_index = InvertedIndex()
    inverted_index.load('inverted_index.pkl')
    
    # نمونه پرس‌وجو برای تست
    sample_query = "bluetooth speaker"
    
    print("\nبدون گسترش پرس‌وجو:")
    retriever = TFIDFRetriever(inverted_index)
    initial_results = retriever.rank_documents(sample_query)
    print(f"نتایج اولیه برای پرس‌وجو: '{sample_query}':")
    for i, (doc_id, score) in enumerate(initial_results, 1):
        print(f"{i}. DocID: {doc_id}, Score: {score:.4f}")
    
    print("\nبا گسترش پرس‌وجو (Pseudo Relevance Feedback):")
    rocchio = RocchioQueryExpansion(inverted_index)
    expanded_query, expanded_results = rocchio.pseudo_relevance_feedback(sample_query, retriever)
    print(f"پرس‌وجوی گسترش یافته: '{expanded_query}'")
    print("نتایج جدید:")
    for i, (doc_id, score) in enumerate(expanded_results, 1):
        print(f"{i}. DocID: {doc_id}, Score: {score:.4f}")

if __name__ == "__main__":
    main()