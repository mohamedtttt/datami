# Student Academic Performance and Risk Analysis

Data Mining final project (AIE323), Project 3.

The system predicts if a student has **Low / Medium / High performance**, predicts the **final grade (0-20)**,
groups students by behaviour, and shows which factors affected the prediction.

Live app: (paste link)  
Demo video: (paste link)

Team: (names)

## Files
| File | What it is |
|---|---|
| `Student_Performance_Risk_Analysis.ipynb` | the whole project (EDA, models, clustering, saves the model) |
| `app.py` | Gradio web app |
| `model.joblib` | trained models made by the notebook |
| `data/` | UCI Student Performance csv files |
| `requirements.txt` | libraries for the app |
| `figures/` | plots made by the notebook |

## Run in Google Colab (easiest)
1. Open https://colab.research.google.com and choose `File > Upload notebook`.
2. Upload `Student_Performance_Risk_Analysis.ipynb`.
3. `Runtime > Run all`. The data downloads by itself (if it fails, Colab asks you to upload `student-por.csv`).
4. The last cell prints a public link (`https://....gradio.live`). Open it to use the app.

## Run on your computer
```
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:7860. To re-train, also run `pip install jupyter seaborn` and run the notebook.

## Deploy for free (Hugging Face Spaces)
1. Make an account on huggingface.co, then `New Space`, SDK = **Gradio**, public.
2. Upload `app.py`, `model.joblib` and `requirements.txt`.
3. Wait for the build. The Space link is the permanent public link.

## Results (test set, 130 students)
| | Baseline | Final model |
|---|---|---|
| Level classification, macro-F1 | 0.24 | 0.80 (Random Forest) |
| Grade prediction, MAE | 2.35 | 0.86 |

Without the previous grades (G1, G2) the macro-F1 is only about 0.57.
The predictions are estimates and not final judgments about students.

Data: Cortez, P. (2008). Student Performance. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
