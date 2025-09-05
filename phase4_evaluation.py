import pandas as pd
import numpy as np
from phase2_retrieval_models import TFIDFRetriever, QueryLikelihoodModel
from phase3_query_expansion import RocchioQueryExpansion
from phase1_inverted_index import InvertedIndex

class Evaluator:
    def __init__(self, inverted_index):
        self.index = inverted_index
        self.label_values = {
            'E': 1.0,   # Exact
            'S': 0.1,   # Substitute
            'C': 0.01,  # Complement
            'I': 0.0    # Irrelevant
        }
    
    def load_test_data(self):
        """بارگذاری داده‌های تست شامل پرس‌وجوها و برچسب‌های مرتبط"""
        queries = pd.read_csv('filtered_reduced_query_test.csv')
        return queries
    
    def compute_ndcg(self, ranked_docs, ground_truth, k=10):
        """محاسبه nDCG@k"""
        # ایجاد یک دیکشنری از relevanceهای واقعی
        gt_relevance = {row['product_id']: self.label_values[row['esci_label']] 
                        for _, row in ground_truth.iterrows()}
        
        # محاسبه DCG
        dcg = 0.0
        for i, (doc_id, _) in enumerate(ranked_docs[:k], 1):
            rel = gt_relevance.get(doc_id, 0.0)
            if i == 1:
                dcg += rel
            else:
                dcg += rel / np.log2(i)
        
        # محاسبه IDCG (بهترین حالت ممکن)
        ideal_sorted = sorted(gt_relevance.values(), reverse=True)[:k]
        idcg = 0.0
        for i, rel in enumerate(ideal_sorted, 1):
            if i == 1:
                idcg += rel
            else:
                idcg += rel / np.log2(i)
        
        # محاسبه nDCG
        ndcg = dcg / idcg if idcg > 0 else 0.0
        return ndcg
    
    def evaluate_model(self, model, use_query_expansion=False):
        """ارزیابی یک مدل بر روی تمام پرس‌وجوهای تست"""
        queries = self.load_test_data()
        total_ndcg = 0.0
        num_queries = 0
        
        # اگر از گسترش پرس‌وجو استفاده می‌کنیم
        rocchio = RocchioQueryExpansion(self.index) if use_query_expansion else None
        
        for query_id in queries['query_id'].unique():
            # دریافت پرس‌وجو و برچسب‌های مرتبط
            query_data = queries[queries['query_id'] == query_id]
            query_text = query_data.iloc[0]['query']
            ground_truth = query_data[['product_id', 'esci_label']]
            
            # بازیابی نتایج
            if use_query_expansion and rocchio:
                expanded_query, ranked_docs = rocchio.pseudo_relevance_feedback(query_text, model)
            else:
                ranked_docs = model.rank_documents(query_text)
            
            # محاسبه nDCG
            ndcg = self.compute_ndcg(ranked_docs, ground_truth)
            total_ndcg += ndcg
            num_queries += 1
            
            # نمایش اطلاعات دیباگ
            print(f"Query: {query_text}")
            if use_query_expansion:
                print(f"Expanded Query: {expanded_query}")
            print(f"nDCG@10: {ndcg:.4f}")
            print("-" * 50)
        
        # محاسبه میانگین nDCG
        mean_ndcg = total_ndcg / num_queries if num_queries > 0 else 0.0
        return mean_ndcg

def main():
    print("بارگذاری شاخص معکوس...")
    inverted_index = InvertedIndex()
    inverted_index.load('inverted_index.pkl')
    
    evaluator = Evaluator(inverted_index)
    
    print("\nارزیابی مدل TF-IDF:")
    tfidf_model = TFIDFRetriever(inverted_index)
    tfidf_ndcg = evaluator.evaluate_model(tfidf_model)
    print(f"\nمیانگین nDCG@10 برای مدل TF-IDF: {tfidf_ndcg:.4f}")
    
    print("\nارزیابی مدل TF-IDF با گسترش پرس‌وجو:")
    tfidf_ndcg_expanded = evaluator.evaluate_model(tfidf_model, use_query_expansion=True)
    print(f"\nمیانگین nDCG@10 برای مدل TF-IDF با گسترش پرس‌وجو: {tfidf_ndcg_expanded:.4f}")
    
    print("\nارزیابی مدل Query Likelihood:")
    ql_model = QueryLikelihoodModel(inverted_index)
    ql_ndcg = evaluator.evaluate_model(ql_model)
    print(f"\nمیانگین nDCG@10 برای مدل Query Likelihood: {ql_ndcg:.4f}")
    
    print("\nارزیابی مدل Query Likelihood با گسترش پرس‌وجو:")
    ql_ndcg_expanded = evaluator.evaluate_model(ql_model, use_query_expansion=True)
    print(f"\nمیانگین nDCG@10 برای مدل Query Likelihood با گسترش پرس‌وجو: {ql_ndcg_expanded:.4f}")

if __name__ == "__main__":
    main()