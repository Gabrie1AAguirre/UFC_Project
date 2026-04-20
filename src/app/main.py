from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import gradio as gr
import uvicorn
import sys
from pathlib import Path

# Fix paths for module execution
root_path = Path(__file__).resolve().parent.parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from src.serving.inference import load_latest_model, predict_match

app = FastAPI(title="UFC Fight Predictor API", version="1.0.0")

# Schemas
class FighterStats(BaseModel):
    Fighter_Name: str = Field(..., examples=["Jon Jones"])
    Height_m: float = Field(..., examples=[1.93])
    Weight_kg: float = Field(..., examples=[93.0])
    Reach_m: float = Field(..., examples=[2.15])
    Stance: str = Field(..., examples=["Orthodox"])
    Age: float = Field(..., examples=[36.0])
    SLpM: float = Field(..., examples=[4.30])
    SApM: float = Field(..., examples=[2.22])
    Str_Acc: float = Field(..., examples=[0.58])
    Str_Def: float = Field(..., examples=[0.64])
    TD_Avg: float = Field(..., examples=[1.85])
    TD_Acc: float = Field(..., examples=[0.45])
    TD_Def: float = Field(..., examples=[0.95])
    Sub_Avg: float = Field(..., examples=[0.8])
    Weight_Class: str = Field(..., examples=["Light Heavyweight"])

class FightRequest(BaseModel):
    fighter1: FighterStats
    fighter2: FighterStats

try:
    model = load_latest_model()
    print("✅ Model loaded successfully from MLflow.")
except Exception as e:
    print(f"⚠️ Warning: Model loading failed ({str(e)}). Train the model first.")
    model = None

@app.get("/")
def read_root():
    return {"status": "ok", "message": "UFC ML API Realtime is Running!"}

@app.post("/predict")
def predict_fight(request: FightRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded. Train first.")
    f1_dict = request.fighter1.model_dump()
    f2_dict = request.fighter2.model_dump()
    
    # Propagate Weight Class for prediction logic
    f2_dict['Weight_Class'] = f1_dict['Weight_Class']
    
    try:
        result = predict_match(f1_dict, f2_dict, model)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Gradio Interface
def gradio_predict(f1_name, f2_name, weight_class,
                   f1_height, f1_weight, f1_reach, f1_stance, f1_age, f1_slpm, f1_sapm, f1_stracc, f1_strdef, f1_tdavg, f1_tdacc, f1_tddef, f1_subavg,
                   f2_height, f2_weight, f2_reach, f2_stance, f2_age, f2_slpm, f2_sapm, f2_stracc, f2_strdef, f2_tdavg, f2_tdacc, f2_tddef, f2_subavg):
    
    if model is None:
        return "Model not found. Run ML training script first."
        
    f1 = {
        "Fighter_Name": f1_name, "Height_m": float(f1_height), "Weight_kg": float(f1_weight), "Reach_m": float(f1_reach),
        "Stance": f1_stance, "Age": float(f1_age), "SLpM": float(f1_slpm), "SApM": float(f1_sapm),
        "Str_Acc": float(f1_stracc), "Str_Def": float(f1_strdef), "TD_Avg": float(f1_tdavg),
        "TD_Acc": float(f1_tdacc), "TD_Def": float(f1_tddef), "Sub_Avg": float(f1_subavg),
        "Weight_Class": weight_class
    }
    
    f2 = {
        "Fighter_Name": f2_name, "Height_m": float(f2_height), "Weight_kg": float(f2_weight), "Reach_m": float(f2_reach),
        "Stance": f2_stance, "Age": float(f2_age), "SLpM": float(f2_slpm), "SApM": float(f2_sapm),
        "Str_Acc": float(f2_stracc), "Str_Def": float(f2_strdef), "TD_Avg": float(f2_tdavg),
        "TD_Acc": float(f2_tdacc), "TD_Def": float(f2_tddef), "Sub_Avg": float(f2_subavg),
        "Weight_Class": weight_class
    }
    
    try:
        res = predict_match(f1, f2, model)
        return (
            f"🏆 Winner Prediction: {res['Prediction']}\n\n"
            f"📊 {f1_name} Win Prob: {res['Fighter_1_Win_Probability']}%\n"
            f"📊 {f2_name} Win Prob: {res['Fighter_2_Win_Probability']}%"
        )
    except Exception as e:
        return f"Prediction Error: {str(e)}"

# Define a simple Gradio layout
with gr.Blocks(title="UFC Fight Predictor Dashboard") as ui:
    gr.Markdown("## 🤼 UFC Fight Outcome Predictor")
    with gr.Row():
        weight_class = gr.Dropdown(["Flyweight", "Bantamweight", "Featherweight", "Lightweight", "Welterweight", "Middleweight", "Light Heavyweight", "Heavyweight", "Women's Strawweight"], label="Weight Class")
        
    with gr.Row():
        with gr.Column(variant="panel"):
            gr.Markdown("### 🥊 Fighter 1 (Blue/Red)")
            f1_name = gr.Textbox(label="Name", value="Fighter 1")
            f1_stance = gr.Dropdown(["Orthodox", "Southpaw", "Switch", "Open Stance"], label="Stance", value="Orthodox")
            f1_age = gr.Number(label="Age", value=30)
            f1_height = gr.Number(label="Height (m)", value=1.80)
            f1_weight = gr.Number(label="Weight (kg)", value=77)
            f1_reach = gr.Number(label="Reach (m)", value=1.82)
            f1_slpm = gr.Number(label="Sig. Strikes/Min (SLpM)", value=3.5)
            f1_sapm = gr.Number(label="Sig. Strikes Abs./Min (SApM)", value=3.0)
            f1_stracc = gr.Number(label="Strike Acc (%)", value=0.45)
            f1_strdef = gr.Number(label="Strike Def (%)", value=0.55)
            f1_tdavg = gr.Number(label="TakeDowns/15m", value=1.0)
            f1_tdacc = gr.Number(label="TD Acc", value=0.40)
            f1_tddef = gr.Number(label="TD Def", value=0.60)
            f1_subavg = gr.Number(label="Submissions/15m", value=0.2)
            
        with gr.Column(variant="panel"):
            gr.Markdown("### 🥊 Fighter 2 (Red/Blue)")
            f2_name = gr.Textbox(label="Name", value="Fighter 2")
            f2_stance = gr.Dropdown(["Orthodox", "Southpaw", "Switch", "Open Stance"], label="Stance", value="Southpaw")
            f2_age = gr.Number(label="Age", value=32)
            f2_height = gr.Number(label="Height (m)", value=1.78)
            f2_weight = gr.Number(label="Weight (kg)", value=77)
            f2_reach = gr.Number(label="Reach (m)", value=1.80)
            f2_slpm = gr.Number(label="Sig. Strikes/Min (SLpM)", value=4.0)
            f2_sapm = gr.Number(label="Sig. Strikes Abs./Min (SApM)", value=4.5)
            f2_stracc = gr.Number(label="Strike Acc (%)", value=0.50)
            f2_strdef = gr.Number(label="Strike Def (%)", value=0.50)
            f2_tdavg = gr.Number(label="TakeDowns/15m", value=2.5)
            f2_tdacc = gr.Number(label="TD Acc", value=0.50)
            f2_tddef = gr.Number(label="TD Def", value=0.50)
            f2_subavg = gr.Number(label="Submissions/15m", value=0.5)
            
    btn = gr.Button("Predict Winner", variant="primary")
    out = gr.Textbox(label="Prediction Result", lines=4)
    
    btn.click(
        fn=gradio_predict, 
        inputs=[f1_name, f2_name, weight_class,
                f1_height, f1_weight, f1_reach, f1_stance, f1_age, f1_slpm, f1_sapm, f1_stracc, f1_strdef, f1_tdavg, f1_tdacc, f1_tddef, f1_subavg,
                f2_height, f2_weight, f2_reach, f2_stance, f2_age, f2_slpm, f2_sapm, f2_stracc, f2_strdef, f2_tdavg, f2_tdacc, f2_tddef, f2_subavg], 
        outputs=out
    )

app = gr.mount_gradio_app(app, ui, path="/ui")

if __name__ == "__main__":
    uvicorn.run("src.app.main:app", host="0.0.0.0", port=8000, reload=True)
