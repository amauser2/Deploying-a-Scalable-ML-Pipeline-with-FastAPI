from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml.data import apply_label, process_data
from ml.model import inference, load_model


class Data(BaseModel):
    age: int = Field(..., example=37)
    workclass: str = Field(..., example="Private")
    fnlgt: int = Field(..., example=178356)
    education: str = Field(..., example="HS-grad")
    education_num: int = Field(..., example=10, alias="education-num")
    marital_status: str = Field(
        ..., example="Married-civ-spouse", alias="marital-status"
    )
    occupation: str = Field(..., example="Prof-specialty")
    relationship: str = Field(..., example="Husband")
    race: str = Field(..., example="White")
    sex: str = Field(..., example="Male")
    capital_gain: int = Field(..., example=0, alias="capital-gain")
    capital_loss: int = Field(..., example=0, alias="capital-loss")
    hours_per_week: int = Field(..., example=40, alias="hours-per-week")
    native_country: str = Field(
        ..., example="United-States", alias="native-country"
    )


model_dir = Path(__file__).resolve().parent / "model"
encoder = load_model(model_dir / "encoder.pkl")
model = load_model(model_dir / "model.pkl.gz")
app = FastAPI()

cat_features = [
    "workclass", "education", "marital-status", "occupation",
    "relationship", "race", "sex", "native-country",
]


@app.get("/")
async def get_root():
    return {"message": "Welcome to the census income prediction API"}


@app.post("/data/")
async def post_inference(data: Data):
    row = pd.DataFrame([data.dict(by_alias=True)])
    X, _, _, _ = process_data(
        row, categorical_features=cat_features, training=False,
        encoder=encoder
    )
    prediction = inference(model, X)
    return {"result": apply_label(prediction)}
