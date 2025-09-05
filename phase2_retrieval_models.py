import math
from collections import defaultdict
import pickle
from phase1_inverted_index import InvertedIndex
from utils import preprocess_text

class TFIDFRetriever:
    def __init__(self, inverted_index):
        self.index = inverted_index
    
    def compute_tfidf(self, query_terms, doc_id):
        """محاسبه امتیاز TF-IDF برای یک سند"""
        score = 0.0
        doc_length = self.index.doc_lengths.get(doc_id, 0)
        
        for term in query_terms:
            # محاسبه TF
            tf = self.index.get_postings(term).get(doc_id, 0) / doc_length if doc_length > 0 else 0
            
            # محاسبه IDF
            df = len(self.index.get_postings(term))
            idf = math.log((self.index.total_docs + 1) / (df + 1)) + 1  # Smoothing
            
            score += tf * idf
        
        return score
    
    def rank_documents(self, query, top_k=10):
        """رتبه‌بندی اسناد بر اساس شباهت کسینوسی"""
        query_terms = preprocess_text(query)
        candidate_docs = self._get_candidate_docs(query_terms)
        
        # محاسبه امتیاز برای اسناد کاندید
        scores = []
        for doc_id in candidate_docs:
            score = self.compute_tfidf(query_terms, doc_id)
            scores.append((doc_id, score))
        
        # مرتب‌سازی بر اساس امتیاز
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:top_k]
    
    def _get_candidate_docs(self, query_terms):
        """دریافت اسناد کاندید حاوی حداقل یکی از واژه‌های پرس‌وجو"""
        candidate_docs = set()
        for term in query_terms:
            postings = self.index.get_postings(term)
            candidate_docs.update(postings.keys())
        return candidate_docs

class QueryLikelihoodModel:
    def __init__(self, inverted_index, lambda_param=0.5):
        self.index = inverted_index
        self.lambda_param = lambda_param  # پارامتر هموارسازی Jelinek-Mercer
        self.total_terms_in_coll = sum(self.index.doc_lengths.values())
    
    def compute_query_likelihood(self, query_terms, doc_id):
        """محاسبه احتمال پرس‌وجو با توجه به سند"""
        log_prob = 0.0
        doc_length = self.index.doc_lengths.get(doc_id, 0)
        
        for term in query_terms:
            # احتمال در مدل سند
            tf = self.index.get_postings(term).get(doc_id, 0)
            p_term_doc = tf / doc_length if doc_length > 0 else 0
            
            # احتمال در مدل مجموعه
            cf = sum(self.index.get_postings(term).values())
            p_term_coll = cf / self.total_terms_in_coll if self.total_terms_in_coll > 0 else 0
            
            # هموارسازی Jelinek-Mercer
            p_smoothed = (1 - self.lambda_param) * p_term_doc + self.lambda_param * p_term_coll
            
            if p_smoothed > 0:
                log_prob += math.log(p_smoothed)
        
        return log_prob
    
    def rank_documents(self, query, top_k=10):
        """رتبه‌بندی اسناد بر اساس احتمال پرس‌وجو"""
        query_terms = preprocess_text(query)
        candidate_docs = self._get_candidate_docs(query_terms)
        
        # محاسبه امتیاز برای اسناد کاندید
        scores = []
        for doc_id in candidate_docs:
            score = self.compute_query_likelihood(query_terms, doc_id)
            scores.append((doc_id, score))
        
        # مرتب‌سازی بر اساس امتیاز
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:top_k]
    
    def _get_candidate_docs(self, query_terms):
        """دریافت اسناد کاندید حاوی حداقل یکی از واژه‌های پرس‌وجو"""
        candidate_docs = set()
        for term in query_terms:
            postings = self.index.get_postings(term)
            candidate_docs.update(postings.keys())
        return candidate_docs

def main():
    print("بارگذاری شاخص معکوس...")
    inverted_index = InvertedIndex()
    inverted_index.load('inverted_index.pkl')
    
    # نمونه پرس‌وجو برای تست
    sample_query = "wireless headphones with noise cancellation"
    
    print("\nتست مدل TF-IDF:")
    tfidf_retriever = TFIDFRetriever(inverted_index)
    tfidf_results = tfidf_retriever.rank_documents(sample_query)
    print(f"نتایج برای پرس‌وجو: '{sample_query}':")
    for i, (doc_id, score) in enumerate(tfidf_results, 1):
        print(f"{i}. DocID: {doc_id}, Score: {score:.4f}")
    
    print("\nتست مدل Query Likelihood:")
    ql_retriever = QueryLikelihoodModel(inverted_index)
    ql_results = ql_retriever.rank_documents(sample_query)
    print(f"نتایج برای پرس‌وجو: '{sample_query}':")
    for i, (doc_id, score) in enumerate(ql_results, 1):
        print(f"{i}. DocID: {doc_id}, Score: {score:.4f}")

if __name__ == "__main__":
    main()