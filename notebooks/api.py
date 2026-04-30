from fastapi import FastAPI ,File, UploadFile , HTTPException 
from infer import classifier 
from PIL import Image
import io       
import numpy as np  
import os
from infer import classifier


app = FastAPI()
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    
        content = await file.read()
        image = Image.open(io.BytesIO(content))
        
        image.save("image.jpg")
        preds = classifier("image.jpg")
        return {"message": "Image received and saved successfully.","preds": preds}
    