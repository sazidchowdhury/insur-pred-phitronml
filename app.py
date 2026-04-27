import gradio as gr
import numpy as np
import pickle

with open("model.pkl", "rb") as f:
    best_model = pickle.load(f)

def predict(age, bmi, children, sex, smoker, region):
    
    sex_male = 1 if sex == "Male" else 0
    smoker_yes = 1 if smoker == "Yes" else 0

    region_northwest = 1 if region == "Northwest" else 0
    region_southeast = 1 if region == "Southeast" else 0
    region_southwest = 1 if region == "Southwest" else 0

    input_data = np.array([[
        age, bmi, children,
        sex_male, smoker_yes,
        region_northwest, region_southeast, region_southwest
    ]])

    return best_model.predict(input_data)[0]

interface = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age"),
        gr.Number(label="BMI"),
        gr.Number(label="Children"),
        gr.Radio(["Male", "Female"], label="Gender"),
        gr.Radio(["Yes", "No"], label="Smoker"),
        gr.Radio(["Northeast", "Northwest", "Southeast", "Southwest"], label="Region")
    ],
    outputs="number",
    title="Insurance Cost Prediction"
)

interface.launch()