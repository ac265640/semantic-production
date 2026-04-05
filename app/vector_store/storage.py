import os
import faiss
import pickle


DATA_DIR = "data"
INDEX_FILE = f"{DATA_DIR}/faiss.index"
META_FILE = f"{DATA_DIR}/metadata.pkl"


def save_index(index, texts):
    os.makedirs(DATA_DIR, exist_ok=True)

    faiss.write_index(index, INDEX_FILE)

    with open(META_FILE, "wb") as f:
        pickle.dump(texts, f)


def load_index():
    if not os.path.exists(INDEX_FILE) or not os.path.exists(META_FILE):
        print("No existing FAISS index found. Starting fresh.")
        return None, []

    try:
        index = faiss.read_index(INDEX_FILE)

        with open(META_FILE, "rb") as f:
            texts = pickle.load(f)

        return index, texts

    except Exception as e:
        print(f"Failed to load index: {e}")
        return None, []