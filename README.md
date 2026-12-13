# plant-leaf-disease-detection
A plant leaf detection app built with transfer learning on MobileNetV2 and python
# Crop Disease Classifier
 
Upload a leaf photo and get the predicted disease and a confidence score.
 
**49 classes · MobileNetV2 · 93% validation accuracy · FastAPI + Lovable**
 
## Screenshots
 <img width="956" height="537" alt="Screenshot 2026-12-11 203108" src="https://github.com/user-attachments/assets/709c7e49-df3e-4feb-a4ed-0d4d4fa83b72" />
 <img width="954" height="374" alt="Screenshot 2026-12-11 203208" src="https://github.com/user-attachments/assets/d31a7e3b-133c-4c14-83a4-0a94684f3d79" />
<img width="954" height="536" alt="Screenshot 2026-12-13 162127" src="https://github.com/user-attachments/assets/3fa42c52-c548-45ee-a61f-e60951977579" />
 
*Frontend built with Lovable (not currently hosted).*
 
## How it works
 
Leaf photo → Lovable web app → Ngrok → FastAPI server → MobileNetV2 model → prediction
 
## What I did
 
- Combined the New Plant Diseases Dataset (by vipoool) with rice, cotton and self-made Naruto leaf symbol(just for fun)
- Trained a MobileNetV2 model in Google Colab
- Served the model from my laptop with FastAPI and connected it to a web frontend through Ngrok
 
## What I learned
 
- **A good score is not the whole story.** My first model reported 93% accuracy but failed 2 of 3 internet photos I tried.
- **Class weights matter.** My added classes had few images, and one weight reached 30. Fine-tuning did not fix the model, so I retrained from scratch with equal weights.
- **Training data sets the limits.** The dataset photos were taken under specific conditions, so results on real-world photos are less reliable.
 
## Next steps
 
- Add real field photos and stronger image augmentation
- Give advice specific to each disease
 
## Run it
 
```bash
pip install -r requirements.txt
python app.py
```
 
Send an image as form data in a POST request to `http://localhost:8000/predict`.
 
## Credits
 
I am still in process of learning to code so most of the code was written with AI assistance
 
