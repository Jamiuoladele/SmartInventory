import cv2
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# QUALITY THRESHOLDS

MIN_FACE_SIZE = 60        # minimum face width/height in pixels
MAX_BLUR_THRESHOLD = 100  # below this = too blurry
MIN_BRIGHTNESS = 40       # below this = too dark
MAX_BRIGHTNESS = 250      # above this = too bright
MIN_FACE_RATIO = 0.1      # face must be at least 10% of image


# BLUR DETECTION


def is_blurry(image, threshold=MAX_BLUR_THRESHOLD):
    """
    Check if image is too blurry
    Uses Laplacian variance method
    Returns (is_blurry, blur_score)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return blur_score < threshold, blur_score


# BRIGHTNESS CHECK


def check_brightness(image):
    """
    Check if image brightness is acceptable
    Returns (is_ok, brightness_value)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    is_ok = MIN_BRIGHTNESS <= brightness <= MAX_BRIGHTNESS
    return is_ok, brightness


# FACE SIZE CHECK


def check_face_size(face_bbox, image_shape):
    """
    Check if detected face is large enough
    face_bbox: (x, y, w, h)
    Returns (is_ok, face_ratio)
    """
    x, y, w, h = face_bbox
    img_h, img_w = image_shape[:2]
    img_area = img_h * img_w
    face_area = w * h
    face_ratio = face_area / img_area

    is_ok = (w >= MIN_FACE_SIZE and
             h >= MIN_FACE_SIZE and
             face_ratio >= MIN_FACE_RATIO)

    return is_ok, face_ratio


# FULL QUALITY VALIDATION


def validate_face_quality(image):
    """
    Full face quality validation
    Checks: face exists, single face,
    not blurry, good brightness, face large enough

    Returns (is_valid, issues_list, details_dict)
    """
    issues = []
    details = {}

    # Load face detector
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    # Check brightness
    brightness_ok, brightness = check_brightness(image)
    details["brightness"] = round(brightness, 1)

    if not brightness_ok:
        if brightness < MIN_BRIGHTNESS:
            issues.append("Image too dark")
        else:
            issues.append("Image too bright")

    # Check blur
    blurry, blur_score = is_blurry(image)
    details["blur_score"] = round(blur_score, 1)

    if blurry:
        issues.append("Image too blurry")

    # Detect faces
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
    )

    details["faces_detected"] = len(faces)

    if len(faces) == 0:
        issues.append("No face detected")
    elif len(faces) > 1:
        issues.append(f"{len(faces)} faces detected — use single face")
    else:
        # Check face size
        size_ok, face_ratio = check_face_size(faces[0], image.shape)
        details["face_ratio"] = round(face_ratio, 3)

        if not size_ok:
            issues.append("Face too small — move closer")

    is_valid = len(issues) == 0

    return is_valid, issues, details

def validate_image_file(image_path):
    """
    Validate image file quality
    Returns (is_valid, issues, details)
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return False, ["Cannot read image file"], {}
        return validate_face_quality(image)
    except Exception as e:
        return False, [f"Error: {e}"], {}

def print_quality_report(is_valid, issues, details):
    """Print quality validation report"""
    print("\n--- Face Quality Report ---")
    print(f"Status: {'✅ PASSED' if is_valid else '❌ FAILED'}")
    print(f"Brightness: {details.get('brightness', 'N/A')}")
    print(f"Blur Score: {details.get('blur_score', 'N/A')}")
    print(f"Faces Found: {details.get('faces_detected', 'N/A')}")
    print(f"Face Ratio: {details.get('face_ratio', 'N/A')}")

    if issues:
        print("\nIssues:")
        for issue in issues:
            print(f"  ❌ {issue}")
    print("---------------------------")

# ============================================
# TEST FACE QUALITY
# ============================================

if __name__ == "__main__":
    print("=" * 50)
    print("   FACE QUALITY SERVICE TEST")
    print("=" * 50)
    print("Face quality service ready!")