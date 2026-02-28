from sklearn.feature_extraction.text import TfidfVectorizer
from clean_text import cleaned_resumes, categories

vectorizer = TfidfVectorizer(stop_words='english')

X = vectorizer.fit_transform(cleaned_resumes)
y = categories

print("Text converted to numbers ")
print("Shape of Feature Matrix:", X.shape)