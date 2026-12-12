# plant-leaf-disease-detection
A plant leaf detection app built with transfer learning on MobileNetV2 and python
# Crop Disease Classifier

A MobileNetV2 image classifier that names crop diseases from a leaf photo, served with FastAPI.

## Model

- 49 classes (see `class_names.json`), including a self-made Naruto leaf symbol class
- Data: New Plant Diseases Dataset (by vipoool), plus rice disease, cotton disease and self-made images
- Trained in Google Colab
- About 93% validation accuracy, measured on dataset images

## Limitations

The model works best on photos like those in the training data. Real-world photos are less reliable. The recommendation text is the same for every result.

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Send an image as form data in a POST request to `http://localhost:8000/predict`.

## Credits

Built with help from Gemini
