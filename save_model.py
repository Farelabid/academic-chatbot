# save_model.py
from sentence_transformers import SentenceTransformer

# Unduh dan simpan model
model = SentenceTransformer("intfloat/multilingual-e5-small")
model.save('./models/multilingual-e5-small')