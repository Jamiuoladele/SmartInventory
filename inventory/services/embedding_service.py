import numpy as np
from deepface import DeepFace
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# SINGLE IMAGE EMBEDDING


def generate_embedding(image_path):
    """
    Generate ArcFace embedding from single image
    Returns numpy array or None if failed
    """
    try:
        result = DeepFace.represent(
            img_path=image_path,
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=False
        )
        if result and len(result) > 0:
            embedding = np.array(result[0]["embedding"])
            return embedding
        return None
    except Exception as e:
        print(f"Embedding error: {e}")
        return None

# AVERAGE EMBEDDING FROM MULTIPLE IMAGES


def generate_average_embedding(photo_paths):
    """
    Generate average embedding from multiple photos
    More accurate than single photo embedding
    Returns average numpy array or None
    """
    embeddings = []
    print(f"\nGenerating embeddings from {len(photo_paths)} photos...")

    for i, path in enumerate(photo_paths):
        print(f"  Processing {i+1}/{len(photo_paths)}: {path}")
        emb = generate_embedding(path)
        if emb is not None:
            embeddings.append(emb)
            print(f"  Embedding {i+1} generated ✅")
        else:
            print(f"  Embedding {i+1} failed ❌")

    if not embeddings:
        print("No embeddings generated!")
        return None

    avg = np.mean(embeddings, axis=0)
    print(f"\nAverage embedding ready!")
    print(f"Generated from: {len(embeddings)}/{len(photo_paths)} photos")
    print(f"Embedding dimensions: {avg.shape}")
    return avg

# TEST EMBEDDING SERVICE


if __name__ == "__main__":
    print("=" * 50)
    print("   EMBEDDING SERVICE TEST")
    print("=" * 50)
    print("Embedding service ready!")
    print("Import this module to use:")
    print("from services.embedding_service import generate_embedding")