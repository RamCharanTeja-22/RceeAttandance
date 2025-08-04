
import cv2
import face_recognition
import numpy as np
import json
import logging
from models import User
import base64
from io import BytesIO
from PIL import Image

def encode_face_from_image(image_data):
    """
    Extract face encoding from base64 image data
    """
    try:
        # Remove data URL prefix if present
        if 'data:image' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64 image
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        
        # Convert PIL image to numpy array
        image_np = np.array(image)
        
        # Convert RGB to BGR for OpenCV
        if len(image_np.shape) == 3:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        # Find face locations
        face_locations = face_recognition.face_locations(image_np)
        
        if not face_locations:
            return None, "No face detected in the image"
        
        if len(face_locations) > 1:
            return None, "Multiple faces detected. Please ensure only one face is visible"
        
        # Extract face encoding
        face_encodings = face_recognition.face_encodings(image_np, face_locations)
        
        if not face_encodings:
            return None, "Could not extract face features"
        
        # Return the first (and only) face encoding
        face_encoding = face_encodings[0].tolist()
        return face_encoding, "Face encoding successful"
        
    except Exception as e:
        logging.error(f"Face encoding error: {e}")
        return None, f"Face processing failed: {str(e)}"

def compare_faces(known_encoding_json, candidate_encoding, tolerance=0.6):
    """
    Compare two face encodings
    """
    try:
        if not known_encoding_json:
            return False
        
        known_encoding = json.loads(known_encoding_json)
        
        # Convert to numpy arrays
        known_encoding = np.array(known_encoding)
        candidate_encoding = np.array(candidate_encoding)
        
        # Calculate face distance
        distance = face_recognition.face_distance([known_encoding], candidate_encoding)[0]
        
        # Return True if faces match (distance is below tolerance)
        return distance <= tolerance
        
    except Exception as e:
        logging.error(f"Face comparison error: {e}")
        return False

def find_matching_user(candidate_encoding):
    """
    Find user with matching face encoding
    """
    try:
        # Get all users with face encodings
        users_with_faces = User.query.filter(User.face_encoding.isnot(None)).all()
        
        for user in users_with_faces:
            if compare_faces(user.face_encoding, candidate_encoding):
                logging.info(f"Face match found for user: {user.username}")
                return user
        
        return None
        
    except Exception as e:
        logging.error(f"Error finding matching user: {e}")
        return None
