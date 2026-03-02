<h1 align="center">
  🏙️ Dubai Real Estate Analytics (LUXE Edition)
</h1>

<p align="center">
  <b>A premium, ML-powered real estate valuation and investment scoring platform.</b><br>
  Built with a stunning "Dark Luxury" UI, this tool empowers investors to predict fair market prices and evaluate properties using a comprehensive 4-dimensional Investment Score.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/Streamlit-Frontend-FF4B4B.svg" alt="Streamlit">
  <img src="https://img.shields.io/badge/PostgreSQL-Database-336791.svg" alt="PostgreSQL">
  <img src="https://img.shields.io/badge/Docker-Supported-2496ED.svg" alt="Docker">
</p>

---

## ✨ Features

- **Luxury Interface**: A highly refined, dark-mode single-page dashboard designed for premium real estate investment analysis.
- **Accurate Price Prediction**: Leverages `scikit-learn` (Random Forest, Gradient Boosting) to estimate property values based on historical Dubai market data.
- **5-Year Growth Forecast**: Dynamic, custom-styled Plotly area charts projecting compounding asset value directly alongside the prediction.
- **Investment Scoring Engine (0-100)**: Calculates an actionable investment verdict (*Strong Buy, Consider, Cautious, Avoid*) based on:
  - 📉 *Undervaluation* (30%)
  - 💰 *Rental Yield* (30%)
  - 📈 *Area Growth* (25%)
  - 🛡️ *Risk Stability* (15%)
- **Microservice Architecture**: Decoupled Streamlit frontend and asynchronous FastAPI backend powered by PostgreSQL.

---

## 🚀 Quickstart (Docker)

The fastest way to launch the entire stack (Database, API, Frontend) is via Docker Compose.

```bash
# Clone the repository
git clone https://github.com/yourusername/dubai-real-estate-analytics.git
cd dubai-real-estate-analytics

# Start all services
docker-compose up --build -d
```

Once the containers are running, navigate to:
- **Lux Dashboard (Streamlit)**: [http://localhost:8501](http://localhost:8501)
- **Backend API Docs (Swagger)**: [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs)

*To view live logs: `docker-compose logs -f`*  
*To spin down the cluster: `docker-compose down`*

---

## 🛠️ Local Development Setup

To run the components directly on your host machine without Docker:

### 1. Requirements
Ensure **Python 3.12+** and a running **PostgreSQL** database are available.

### 2. Environment Variables
Copy the safely templated example config to set up your `.env`:
```bash
cp .env.example .env
```
Edit `.env` and set `DATABASE_URL` to your PostgreSQL instance (e.g., `postgresql+asyncpg://user:pass@localhost:5432/dbname`).

### 3. Install Dependencies
Dependencies are strictly scoped by component:
```bash
# Machine Learning Pipeline
pip install -r pipeline/requirements.txt

# FastAPI Backend
pip install -r backend/requirements.txt

# Streamlit Frontend
pip install -r frontend/requirements.txt
```

### 4. Running the ML Pipeline
Train the prediction models by placing your raw dataset in `data/raw/` and running:
```bash
python -m pipeline.run_pipeline
```
*(This automatically generates the `.pkl` models required by the backend).*

### 5. Running the Application

**Start the FastAPI Backend:**
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```
*(Tables map to the database automatically on startup).*

**Start the Streamlit Frontend:**
Open a new terminal window:
```bash
API_BASE_URL=http://localhost:8000/api/v1 streamlit run frontend/app.py
```

---

## 🧪 Testing

The codebase includes test coverage utilizing `pytest`.

```bash
# Run backend and pipeline tests
pytest pipeline/tests/ -v
pytest backend/tests/ -v
```

---

## 📄 License
This project is licensed under the MIT License.
