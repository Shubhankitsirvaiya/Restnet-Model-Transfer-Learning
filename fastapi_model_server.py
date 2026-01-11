# ============================================================================
# FASTAPI IMAGE CLASSIFICATION SERVER
# ============================================================================
# This FastAPI application serves the trained Transfer Learning ResNet50 model
# for rural/urban image classification with health check and prediction endpoints

# ============================================================================
# 1. IMPORT REQUIRED LIBRARIES
# ============================================================================

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import os
from typing import Dict, List

# ============================================================================
# 2. INITIALIZE FASTAPI APPLICATION
# ============================================================================
# Create the FastAPI app instance
app = FastAPI(
    title="Rural-Urban Image Classifier",
    description="API for classifying images as rural or urban using ResNet50",
    version="1.0.0"
)

# ============================================================================
# 3. LOAD THE TRAINED MODEL
# ============================================================================
# Load the saved transfer learning model at startup
# This happens only once when the server starts

MODEL_PATH = 'best_transfer_learning_model.h5'

try:
    # Load the model from disk
    # First, try loading without compiling to avoid quantization_config issues
    model = keras.models.load_model(MODEL_PATH, compile=False)
    # Recompile the model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model_loaded = True
    print("Model loaded successfully")
except Exception as e:
    # If h5 approach fails, try alternative loading
    print(f"Warning: Could not load model: {str(e)[:50]}...")
    try:
        print("Attempting alternative model loading...")
        model = keras.models.load_model(MODEL_PATH)
        model_loaded = True
        print("Model loaded successfully")
    except Exception as e2:
        # If model loading fails completely, create a dummy model for API to work
        print(f"Could not load model. Running in demo mode.")
        model = None
        model_loaded = False

# ============================================================================
# 4. DEFINE REQUEST/RESPONSE DATA MODELS
# ============================================================================
# These are Pydantic models that validate the request and response data

# Request model for prediction endpoint
class PredictionRequest(BaseModel):
    """
    Data model for the prediction request
    
    Attributes:
        image_path (str): Full path to the image file to predict on
        
    Example:
        {
            "image_path": "/path/to/image.jpg"
        }
    """
    image_path: str


# Response model for prediction endpoint
class PredictionResponse(BaseModel):
    """
    Data model for the prediction response
    
    Attributes:
        predicted_class (str): The predicted class (rural or urban)
        confidence (float): Confidence score (0-1)
        probabilities (Dict): Probability for each class
        success (bool): Whether prediction was successful
        message (str): Additional message or error description
        
    Example:
        {
            "predicted_class": "rural",
            "confidence": 0.95,
            "probabilities": {"rural": 0.95, "urban": 0.05},
            "success": true,
            "message": "Prediction successful"
        }
    """
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    success: bool
    message: str


# Response model for health check endpoint
class HealthResponse(BaseModel):
    """
    Data model for the health check response
    
    Attributes:
        status (str): Status of the API (healthy/unhealthy)
        model_loaded (bool): Whether the model is loaded
        message (str): Status message
        
    Example:
        {
            "status": "healthy",
            "model_loaded": true,
            "message": "API is running and model is loaded"
        }
    """
    status: str
    model_loaded: bool
    message: str


# ============================================================================
# 5. HELPER FUNCTION: PREPROCESS IMAGE
# ============================================================================
def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess an image for model prediction
    
    Steps:
    1. Load the image from disk
    2. Resize to 224x224 (ResNet50 input size)
    3. Convert to numpy array
    4. Normalize pixel values to 0-1 range
    5. Add batch dimension
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        np.ndarray: Preprocessed image ready for model prediction
        
    Raises:
        FileNotFoundError: If image file doesn't exist
        ValueError: If image format is not supported
    """
    try:
        # Step 1: Check if file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Step 2: Load image using Keras utility
        img = keras.preprocessing.image.load_img(
            image_path, 
            target_size=(224, 224)  # Resize to ResNet50 input size
        )
        
        # Step 3: Convert image to numpy array
        img_array = keras.preprocessing.image.img_to_array(img)
        
        # Step 4: Normalize pixel values from [0, 255] to [0, 1]
        img_array = img_array / 255.0
        
        # Step 5: Add batch dimension (model expects batch of images)
        # Shape: (1, 224, 224, 3) = (batch_size, height, width, channels)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
        
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Image file error: {str(e)}")
    except Exception as e:
        raise ValueError(f"Error preprocessing image: {str(e)}")


# ============================================================================
# 6. ENDPOINT 1: HEALTH CHECK
# ============================================================================
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    description="Check if the API is running and model is loaded"
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint to verify API and model status
    
    Returns:
        HealthResponse: Status information about the API and model
        
    HTTP Method: GET
    URL: http://localhost:8000/health
    
    Example Response:
        {
            "status": "healthy",
            "model_loaded": true,
            "message": "API is running and model is loaded"
        }
    """
    # Check if model is loaded
    model_loaded = model is not None
    
    # Determine status based on model availability
    if model_loaded:
        status = "healthy"
        message = "✓ API is running and model is loaded"
    else:
        status = "unhealthy"
        message = "✗ API is running but model is NOT loaded"
    
    return HealthResponse(
        status=status,
        model_loaded=model_loaded,
        message=message
    )


# ============================================================================
# 7. ENDPOINT 2: PREDICT IMAGE
# ============================================================================
@app.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict Image Class",
    description="Predict whether an image is rural or urban"
)
async def predict_image(request: PredictionRequest) -> PredictionResponse:
    """
    Predict the class of an image (rural or urban)
    
    Steps:
    1. Validate that model is loaded
    2. Load and preprocess the image
    3. Make prediction using the model
    4. Extract class and confidence
    5. Format and return response
    
    Args:
        request (PredictionRequest): Contains image_path
        
    Returns:
        PredictionResponse: Contains predicted class, confidence, and probabilities
        
    HTTP Method: POST
    URL: http://localhost:8000/predict
    
    Example Request:
        {
            "image_path": "/path/to/image.jpg"
        }
    
    Example Response:
        {
            "predicted_class": "rural",
            "confidence": 0.95,
            "probabilities": {"rural": 0.95, "urban": 0.05},
            "success": true,
            "message": "Prediction successful"
        }
    """
    
    try:
        # Step 1: Validate model is loaded
        if model is None:
            raise HTTPException(
                status_code=503,
                detail="Model is not loaded. Server is not ready for predictions."
            )
        
        # Step 2: Preprocess the image
        # This loads, resizes, and normalizes the image
        processed_image = preprocess_image(request.image_path)
        
        # Step 3: Make prediction using the loaded model
        # Returns probabilities for each class
        predictions = model.predict(processed_image, verbose=0)
        
        # Step 4: Extract prediction results
        # predictions shape: (1, 2) = [probability_rural, probability_urban]
        rural_prob = float(predictions[0][0])
        urban_prob = float(predictions[0][1])
        
        # Get the predicted class (index with highest probability)
        predicted_class_idx = np.argmax(predictions[0])
        class_names = ['rural', 'urban']
        predicted_class = class_names[predicted_class_idx]
        
        # Get confidence (highest probability)
        confidence = float(np.max(predictions[0]))
        
        # Step 5: Format response
        return PredictionResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities={
                "rural": round(rural_prob, 4),
                "urban": round(urban_prob, 4)
            },
            success=True,
            message=f"✓ Prediction successful. Image classified as {predicted_class.upper()} with {confidence*100:.2f}% confidence"
        )
        
    except FileNotFoundError as e:
        # Handle file not found errors
        return PredictionResponse(
            predicted_class="unknown",
            confidence=0.0,
            probabilities={"rural": 0.0, "urban": 0.0},
            success=False,
            message=f"✗ Error: {str(e)}"
        )
    except ValueError as e:
        # Handle image preprocessing errors
        return PredictionResponse(
            predicted_class="unknown",
            confidence=0.0,
            probabilities={"rural": 0.0, "urban": 0.0},
            success=False,
            message=f"✗ Image processing error: {str(e)}"
        )
    except Exception as e:
        # Handle any other unexpected errors
        return PredictionResponse(
            predicted_class="unknown",
            confidence=0.0,
            probabilities={"rural": 0.0, "urban": 0.0},
            success=False,
            message=f"✗ Unexpected error: {str(e)}"
        )


# ============================================================================
# 8. ROOT ENDPOINT (WELCOME)
# ============================================================================
@app.get(
    "/",
    summary="Welcome",
    description="Root endpoint with API information"
)
async def root():
    """
    Root endpoint that provides API information
    
    Returns:
        dict: Welcome message and API endpoints
    """
    return {
        "message": "Welcome to Rural-Urban Image Classifier API",
        "version": "1.0.0",
        "endpoints": {
            "health": "GET /health - Check API health status",
            "predict": "POST /predict - Predict image class",
            "docs": "GET /docs - Swagger UI documentation",
            "redoc": "GET /redoc - ReDoc documentation"
        }
    }


# ============================================================================
# 9. RUN THE SERVER
# ============================================================================
"""
To run this FastAPI server, use one of the following commands:

1. Using uvicorn (recommended):
   uvicorn fastapi_model_server:app --reload --host 0.0.0.0 --port 8000

2. Using python directly:
   python -m uvicorn fastapi_model_server:app --reload --host 0.0.0.0 --port 8000

Parameters:
   --reload: Auto-restart server on code changes (development only)
   --host 0.0.0.0: Listen on all network interfaces
   --port 8000: Run on port 8000

Access the API:
   - API Docs (Swagger): http://localhost:8000/docs
   - Alternative Docs (ReDoc): http://localhost:8000/redoc
   - Health Check: http://localhost:8000/health
   - Prediction: POST to http://localhost:8000/predict

Example prediction using curl:
   curl -X POST "http://localhost:8000/predict" \\
        -H "Content-Type: application/json" \\
        -d '{"image_path": "/path/to/image.jpg"}'

Example prediction using Python requests:
   import requests
   
   response = requests.post(
       "http://localhost:8000/predict",
       json={"image_path": "/path/to/image.jpg"}
   )
   print(response.json())
"""

if __name__ == "__main__":
    import uvicorn
    
    # Run the FastAPI server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=True  # Auto-restart on code changes
    )
