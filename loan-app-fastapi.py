from fastapi import FastAPI
from pydantic import BaseModel
import pickle

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/ping")
async def ping():
    return "<p>Hello, I am under the water!</p>"

@app.get("/json")
async def json():
    return {"message": "Hello, I am JSON"}

model = open("./classifier.pkl", "rb")
clf = pickle.load(model)

class Item(BaseModel):
    gender: str
    married: str
    applicant_income: float
    loan_amount: float
    credit_history: str

@app.post("/predict")
async def predict(item: Item):
    gender = 0 if item.gender == "Male" else 1
    married = 1 if item.married == "Yes" else 0
    credit_history = float(0 if item.credit_history == "Unclear Debts" else 1)
    loan_amount = float(item.loan_amount)
    applicant_income = float(item.applicant_income)

    result = clf.predict([[gender, married, applicant_income, loan_amount, credit_history]])
    pred = "Rejected" if result == 0 else "Approved"
    return {"Loan Approval Status": pred}
