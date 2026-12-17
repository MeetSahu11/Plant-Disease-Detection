# Plant Disease Detection
By Meet Sahu — MBA Tech (CS), NMIMS Indore

Upload a leaf photo, AI predicts disease with top-3 guesses and simple care info.
Learning project, not expert farming advice.

## Result
- Dataset: PlantVillage, 54,000+ leaf images, 38 classes
- Model: MobileNetV2 transfer learning, TensorFlow/Keras
- Training: Google Colab T4 GPU, 8 epochs, 80/20 train-validation split
- Best validation accuracy: 96.2%
- App: Streamlit web app

## How it works
1. Dataset photos with disease labels
2. MobileNetV2 base frozen, final layer trained for 38 classes
3. App resizes uploaded photo to 224x224, model predicts, top-3 shown with confidence and care info

## Run
pip install -r requirements.txt
py -m streamlit run app.py
(plant_model.keras + labels.json must be in same folder)
