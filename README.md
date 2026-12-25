# 📉 ProfitLeak AI: Business Intelligence Investigator

ProfitLeak AI is an end-to-end Machine Learning and Business Intelligence application designed to investigate retail transaction data, identify profit leakage, uncover loss-making products, predict transaction risks, and generate AI-driven executive insights.

---

## 🚀 Key Features
- **Executive Dashboard:** Tracks sales, profit, margin, and losses with date, category, region, segment, market, and year filters; includes monthly trends and top/worst product rankings.
- **Custom Dataset Upload:** Analyze CSV and Excel workbooks with worksheet selection, automatic column suggestions, editable field mapping, required-field/type validation, and source-data preview. Uploaded datasets with enough profitable and loss-making examples can also train and validate a dataset-specific transaction risk model.
- **Exploratory Data Analysis (EDA):** Identifies unprofitable products and sub-categories (e.g., Tables), regional performance, discount patterns, and other high-risk operational patterns.
- **Machine Learning Risk Prediction:** Shows loss/profit scores, a risk band, historical loss-rate context, the strongest model contribution factors, and the inputs used for a prediction. Uploaded datasets train and validate their own Logistic Regression model when enough examples are available.
- **Interactive Streamlit Dashboard:** Provides real-time metrics, profitability charts, transaction risk simulation, and automated AI reporting.
- **Gemini AI Business Analyst:** Uses the Google GenAI SDK and Gemini 3.5 Flash-Lite for faster summaries, with Gemini 3.8 Flash as a fallback.

---

## 🛠️ Technology Stack
- **Python** (Pandas, NumPy, Scikit-learn)
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Dashboard:** Streamlit
- **AI Integration:** Google GenAI SDK (`google-genai`), Gemini 3.5 Flash-Lite, and Gemini 3.8 Flash fallback
- **Model Serialization:** Joblib

---

## Web API service

The React app communicates with Express. Express uses MongoDB for dataset persistence and calls the private FastAPI service for dataset mapping, analytics, and risk predictions.

1. Install the Python dependencies from this directory:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Set `PYTHON_API_TOKEN` to the same secret used in `backend\.env`, then start the service:

   ```powershell
   $env:PYTHON_API_TOKEN = "replace-with-a-long-random-secret"
   python -m uvicorn api:app --host 127.0.0.1 --port 8000
   ```

   Keep this process running while using the web app. If uploads fail with a connection-refused error, restart FastAPI and verify `http://127.0.0.1:8000/health` before retrying.

3. Configure `PYTHON_API_URL=http://127.0.0.1:8000` and the matching `PYTHON_API_TOKEN` in `backend\.env`.
4. Start Express from `backend\` with `npm run dev`, then start React from `frontend\` with `npm run dev`.

The browser never calls FastAPI or MongoDB directly. Use `/api/health` to see backend, Python service, and persistence status.

## 📂 Project Architecture
```text
ProfitLeak-AI/
│
├── services/
│   └── gemini_service.py
│
├── api.py
├── app.py
├── train_model.py
├── requirements.txt
├── .env
└── README.md