from transformers import pipeline 
classifier = pipeline("image-classification", model=r"D:\cv\class_product\my_model")

if __name__ == "__main__":
 preds = classifier("data/ramadanrecipe_recipe_5_719.jpg")
 print(preds)    