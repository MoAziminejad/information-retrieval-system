from utils import preprocess_text
import pandas as pd
from collections import defaultdict
import pickle
import time
import os

class InvertedIndex:
    def __init__(self):
        self.index = defaultdict(dict)
        self.doc_lengths = {}
        self.total_docs = 0
    
    def build_index(self, documents):
        """ساخت شاخص معکوس"""
        self.total_docs = len(documents)
        print(f"\nدر حال ساخت شاخص...")
        
        start_time = time.time()
        
        for doc_id, text in documents.items():
            tokens = preprocess_text(text)
            
            if not tokens:  # اگر متن خالی شد
                continue
                
            term_freq = defaultdict(int)
            for token in tokens:
                term_freq[token] += 1
            
            for term, freq in term_freq.items():
                self.index[term][doc_id] = freq
            
            self.doc_lengths[doc_id] = len(tokens)
        
        elapsed = time.time() - start_time
        print(f"ساخت شاخص در {elapsed:.2f} ثانیه تکمیل شد")
        print(f"تعداد واژه‌های منحصر به فرد: {len(self.index)}")
        print(f"میانگین طول اسناد: {sum(self.doc_lengths.values())/len(self.doc_lengths):.1f}")

    def save(self, filename):
        """ذخیره شاخص در فایل"""
        with open(filename, 'wb') as f:
            pickle.dump({
                'index': dict(self.index),
                'doc_lengths': self.doc_lengths,
                'total_docs': self.total_docs
            }, f)
        print(f"\nشاخص با موفقیت در {filename} ذخیره شد")
        print(f"حجم فایل: {os.path.getsize(filename)/1024:.2f} KB")

    def load(self, filename):
        """بارگذاری شاخص از فایل"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.index = defaultdict(dict, data['index'])
            self.doc_lengths = data['doc_lengths']
            self.total_docs = data['total_docs']
        print(f"\nشاخص از {filename} بارگذاری شد")
        print(f"تعداد واژه‌ها: {len(self.index)}")
        print(f"تعداد اسناد: {self.total_docs}")

def load_data():
    """بارگذاری داده‌ها"""
    try:
        products = pd.read_csv('filtered_products1.csv')
        print("\nاطلاعات فایل داده:")
        print(products.info())
        
        documents = {}
        
        for _, row in products.iterrows():
            doc_id = row['product_id']
            text = f"{row.get('product_title', '')} {row.get('product_description', '')} {row.get('product_brand', '')}"
            documents[doc_id] = text
        
        return documents
    
    except Exception as e:
        print(f"\nخطا در بارگذاری داده‌ها: {str(e)}")
        return {}

def main():
    # ابتدا منابع NLTK را دانلود کنید
    import nltk
    nltk.download('punkt')
    nltk.download('stopwords')
    
    print("در حال بارگذاری داده‌ها...")
    documents = load_data()
    print(f"\nتعداد اسناد بارگذاری شده: {len(documents)}")
    
    if not documents:
        print("خطا: هیچ سندی بارگذاری نشد. لطفا فایل داده را بررسی کنید.")
        return
    
    # ساخت شاخص
    inverted_index = InvertedIndex()
    inverted_index.build_index(documents)
    
    # تست با واژه‌های نمونه
    test_terms = ['phone', 'headphone', 'case', 'battery']
    for term in test_terms:
        processed = preprocess_text(term)
        if processed:
            term = processed[0]
        print(f"\nواژه: '{term}'")
        postings = inverted_index.index.get(term, {})
        print(f"تعداد اسناد حاوی واژه: {len(postings)}")
        if postings:
            print(f"نمونه اسناد: {list(postings.items())[:3]}")
    
    # ذخیره شاخص
    inverted_index.save('inverted_index.pkl')

if __name__ == "__main__":
    main()