import re
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag
from nltk.corpus import wordnet
import pandas as pd

# Initialize tools
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def simple_preprocess(text):
    """پیش‌پردازش پایه بدون تغییر شکل کلمات"""
    if not isinstance(text, str) or pd.isna(text):
        return []
    
    # حذف اعداد و کاراکترهای خاص
    text = re.sub(r'[^a-zA-Z\s]', ' ', text.lower())
    
    # توکن‌سازی
    tokens = word_tokenize(text)
    
    # حذف stopwords و کلمات کوتاه
    return [
        token 
        for token in tokens 
        if token not in stop_words and len(token) > 2
    ]

def preprocess_text(text, method='simple'):
    """تابع اصلی پیش‌پردازش"""
    if method == 'simple':
        return simple_preprocess(text)
    return simple_preprocess(text)  # فعلاً فقط از روش ساده استفاده می‌کنیم