"""
Data loading, validation, cleaning, and Ukrainian feature label mapping
for the IBM Telco Customer Churn dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.datasets import fetch_openml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "telco_churn.csv"
CLEAN_DATA_PATH = DATA_DIR / "telco_churn_clean.csv"

PUBLIC_MIRRORS: List[str] = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

NUMERIC_FEATURES: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES: List[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Ukrainian human-readable labels for raw and one-hot encoded features
FEATURE_LABELS_UA: Dict[str, str] = {
    # Numeric
    "tenure": "Стаж клієнта (міс.)",
    "MonthlyCharges": "Щомісячний платіж ($)",
    "TotalCharges": "Загальні витрати ($)",
    # Raw categorical
    "gender": "Стать",
    "SeniorCitizen": "Особа старшого віку (65+)",
    "Partner": "Наявність партнера",
    "Dependents": "Наявність утриманців",
    "PhoneService": "Телефонний зв'язок",
    "MultipleLines": "Кілька ліній зв'язку",
    "InternetService": "Тип інтернету",
    "OnlineSecurity": "Онлайн-безпека",
    "OnlineBackup": "Хмарне резервування",
    "DeviceProtection": "Захист пристроїв",
    "TechSupport": "Технічна підтримка",
    "StreamingTV": "Стримінг ТБ",
    "StreamingMovies": "Стримінг фільмів",
    "Contract": "Тип контракту",
    "PaperlessBilling": "Безпаперовий білінг",
    "PaymentMethod": "Спосіб оплати",
    # One-hot encoded features (drop='if_binary')
    "gender_Male": "Стать: чоловіча",
    "SeniorCitizen_Yes": "Старший вік (65+)",
    "Partner_Yes": "Наявність партнера: так",
    "Dependents_Yes": "Наявність утриманців: так",
    "PhoneService_Yes": "Телефонний зв'язок: так",
    "PaperlessBilling_Yes": "Безпаперовий білінг: так",
    "MultipleLines_No": "Кілька ліній: ні",
    "MultipleLines_No phone service": "Кілька ліній: без тел. зв'язку",
    "MultipleLines_Yes": "Кілька ліній: так",
    "InternetService_DSL": "Інтернет: DSL",
    "InternetService_Fiber optic": "Інтернет: оптоволокно",
    "InternetService_No": "Інтернет: відсутній",
    "OnlineSecurity_No": "Онлайн-безпека: ні",
    "OnlineSecurity_No internet service": "Онлайн-безпека: без інтернету",
    "OnlineSecurity_Yes": "Онлайн-безпека: так",
    "OnlineBackup_No": "Резервування: ні",
    "OnlineBackup_No internet service": "Резервування: без інтернету",
    "OnlineBackup_Yes": "Резервування: так",
    "DeviceProtection_No": "Захист пристроїв: ні",
    "DeviceProtection_No internet service": "Захист пристроїв: без інтернету",
    "DeviceProtection_Yes": "Захист пристроїв: так",
    "TechSupport_No": "Техпідтримка: ні",
    "TechSupport_No internet service": "Техпідтримка: без інтернету",
    "TechSupport_Yes": "Техпідтримка: так",
    "StreamingTV_No": "Стримінг ТБ: ні",
    "StreamingTV_No internet service": "Стримінг ТБ: без інтернету",
    "StreamingTV_Yes": "Стримінг ТБ: так",
    "StreamingMovies_No": "Стримінг фільмів: ні",
    "StreamingMovies_No internet service": "Стримінг фільмів: без інтернету",
    "StreamingMovies_Yes": "Стримінг фільмів: так",
    "Contract_Month-to-month": "Контракт: помісячний",
    "Contract_One year": "Контракт: 1 рік",
    "Contract_Two year": "Контракт: 2 роки",
    "PaymentMethod_Bank transfer (automatic)": "Оплата: автопереказ (банк)",
    "PaymentMethod_Credit card (automatic)": "Оплата: автосписання (картка)",
    "PaymentMethod_Electronic check": "Оплата: електронний чек",
    "PaymentMethod_Mailed check": "Оплата: поштовий чек",
}

CONTRACT_LABELS_UA: Dict[str, str] = {
    "Month-to-month": "Помісячний",
    "One year": "1 рік",
    "Two year": "2 роки",
}

INTERNET_LABELS_UA: Dict[str, str] = {
    "Fiber optic": "Оптоволокно",
    "DSL": "DSL",
    "No": "Без інтернету",
}

PAYMENT_LABELS_UA: Dict[str, str] = {
    "Electronic check": "Електронний чек",
    "Mailed check": "Поштовий чек",
    "Bank transfer (automatic)": "Банківський автопереказ",
    "Credit card (automatic)": "Автосписання з картки",
}


def get_feature_label_ua(feature_name: str) -> str:
    """Return a clean Ukrainian label for a raw or transformed feature name."""
    cleaned = feature_name
    for prefix in ("num__", "cat__"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return FEATURE_LABELS_UA.get(cleaned, cleaned)


def download_raw_dataset(destination: Path = RAW_DATA_PATH) -> Path:
    """Download the real IBM Telco Customer Churn dataset if not present locally."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 100_000:
        logger.info("Using cached dataset at %s", destination)
        return destination

    last_error: Exception | None = None
    for url in PUBLIC_MIRRORS:
        try:
            logger.info("Downloading IBM Telco Customer Churn from %s", url)
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            text = resp.text
            if "customerID" in text and "TotalCharges" in text and "Churn" in text:
                destination.write_text(text, encoding="utf-8")
                logger.info("Saved raw dataset to %s (%d bytes)", destination, destination.stat().st_size)
                return destination
        except Exception as exc:  # pragma: no cover - fallback path
            logger.warning("Failed downloading from %s: %s", url, exc)
            last_error = exc

    # Fallback: OpenML dataset 42178 (Telco-Customer-Churn)
    try:
        logger.info("Falling back to OpenML (data_id=42178)...")
        bunch = fetch_openml(data_id=42178, as_frame=True)
        df = bunch.frame
        if "customerID" not in df.columns:
            df.insert(0, "customerID", [f"CUST-{i:05d}" for i in range(len(df))])
        df.to_csv(destination, index=False)
        logger.info("Saved raw dataset from OpenML to %s", destination)
        return destination
    except Exception as exc:
        raise RuntimeError(
            f"Could not download IBM Telco Customer Churn dataset from any mirror or OpenML. Last error: {last_error}"
        ) from exc


def load_and_clean_data(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict]:
    """
    Load raw IBM Telco Customer Churn CSV, validate schema, clean data without
    target/cross-row leakage, persist cleaned CSV, and return (X, y, customer_ids, meta).
    """
    download_raw_dataset(raw_path)
    df_raw = pd.read_csv(raw_path, dtype={"TotalCharges": str})

    n_rows_raw, n_cols_raw = df_raw.shape
    duplicate_ids = int(df_raw["customerID"].duplicated().sum()) if "customerID" in df_raw.columns else 0
    duplicate_rows = int(df_raw.duplicated().sum())

    # Identify whitespace/blank strings in TotalCharges before conversion
    tc_raw = df_raw["TotalCharges"].astype(str)
    blank_total_charges_mask = tc_raw.str.strip().eq("") | df_raw["TotalCharges"].isna()
    n_blank_total_charges = int(blank_total_charges_mask.sum())
    n_tenure_zero = int((df_raw["tenure"] == 0).sum())
    n_blank_and_tenure_zero = int((blank_total_charges_mask & (df_raw["tenure"] == 0)).sum())

    df = df_raw.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")

    # Deterministic domain-level cleaning (zero cross-row statistics -> zero leakage):
    # Customers with tenure == 0 have accumulated $0.00 in TotalCharges.
    tenure_zero_missing = df["TotalCharges"].isna() & (df["tenure"] == 0)
    df.loc[tenure_zero_missing, "TotalCharges"] = 0.0

    remaining_missing_after_clean = int(df.isna().sum().sum())

    # Normalize SeniorCitizen to uniform Yes/No categorical label
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).astype(str)
    else:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str).replace({"0": "No", "1": "Yes"})

    # Strip whitespace in all string columns
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()

    # Target encoding: Yes -> 1 (Churn), No -> 0 (Retained)
    y = df["Churn"].astype(str).str.strip().map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError(f"Unexpected values in target column 'Churn': {df['Churn'].unique().tolist()}")
    y = y.astype(int)
    y.name = "Churn"

    customer_ids = df["customerID"].astype(str).copy()
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()

    # Save cleaned dataset
    clean_df = pd.concat([customer_ids, X, y], axis=1)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)

    n_churn = int(y.sum())
    n_retained = int((y == 0).sum())
    churn_rate = float(y.mean())

    meta = {
        "dataset_name": "IBM Telco Customer Churn",
        "source": "IBM Sample Data Sets / Public Telco Customer Churn CSV",
        "n_rows_raw": int(n_rows_raw),
        "n_cols_raw": int(n_cols_raw),
        "n_rows_clean": int(len(df)),
        "n_features_total": int(len(feature_cols)),
        "n_numeric_features": int(len(NUMERIC_FEATURES)),
        "n_categorical_features": int(len(CATEGORICAL_FEATURES)),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "duplicate_ids": duplicate_ids,
        "duplicate_rows": duplicate_rows,
        "n_blank_total_charges_raw": n_blank_total_charges,
        "n_tenure_zero": n_tenure_zero,
        "n_blank_and_tenure_zero": n_blank_and_tenure_zero,
        "remaining_missing_after_clean": remaining_missing_after_clean,
        "n_churn": n_churn,
        "n_retained": n_retained,
        "churn_rate": round(churn_rate, 6),
        "churn_rate_pct": round(churn_rate * 100.0, 2),
        "retained_rate_pct": round((1.0 - churn_rate) * 100.0, 2),
        "imbalance_ratio": round(n_retained / n_churn, 4),
    }

    logger.info(
        "Loaded & cleaned dataset: %d rows, %d predictors (%d num, %d cat), churn=%.2f%% (%d/%d), "
        "fixed %d blank TotalCharges (tenure==0).",
        meta["n_rows_clean"],
        meta["n_features_total"],
        meta["n_numeric_features"],
        meta["n_categorical_features"],
        meta["churn_rate_pct"],
        n_churn,
        meta["n_rows_clean"],
        n_blank_and_tenure_zero,
    )
    return X, y, customer_ids, meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    X_out, y_out, ids_out, meta_out = load_and_clean_data()
    print(meta_out)
