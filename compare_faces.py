import json
import sys
from deepface import DeepFace


def compare_two_faces(img1_path: str, img2_path: str, model_name: str = "ArcFace") -> dict:
    result = DeepFace.verify(
        img1_path=img1_path,
        img2_path=img2_path,
        model_name=model_name,
        detector_backend="retinaface",
        distance_metric="cosine",
        enforce_detection=True,
    )

    distance = float(result["distance"])
    threshold = float(result["threshold"])
    verified = bool(result["verified"])

    similarity_percent = round(max(0.0, min(1.0, 1.0 - distance)) * 100, 1)
    threshold_percent = round((1.0 - threshold) * 100, 1)

    return {
        "сходство_в_процентах": f"{similarity_percent}%",
        "порог_совпадения_от": f"{threshold_percent}%",
        "один_человек": "Да" if verified else "Нет",
        "similarity_percent": similarity_percent,
        "threshold_percent": threshold_percent,
        "verified_same_person": verified,
        "distance": round(distance, 4),
        "threshold": round(threshold, 4),
    }


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python compare_faces.py <img1> <img2>")
        sys.exit(1)

    try:
        output = compare_two_faces(sys.argv[1], sys.argv[2])
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        print(json.dumps(output, ensure_ascii=False, indent=2))
    except Exception as e:
        err = {"error": str(e)}
        with open("result.json", "w", encoding="utf-8") as f:
            json.dump(err, f, ensure_ascii=False, indent=2)
        print(json.dumps(err, ensure_ascii=False, indent=2))
        sys.exit(1)
