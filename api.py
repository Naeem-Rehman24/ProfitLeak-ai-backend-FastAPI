import logging
import os
import re
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@asynccontextmanager
async def lifespan(application: FastAPI):
    logger = logging.getLogger("uvicorn.error")
    for route in application.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if path and methods:
            for method in sorted(methods):
                logger.info("Mounted %s %s", method, path)
    yield


app = FastAPI(
    title="ProfitLeak AI Processing API",
    version="1.0.0",
    lifespan=lifespan,
)

FIELD_ALIASES = {
    "sales": ["sales", "revenue", "net sales", "gross sales", "amount", "turnover", "order value"],
    "profit": ["profit", "net profit", "profit amount", "gross profit", "net income"],
    "quantity": ["quantity", "qty", "units", "units sold"],
    "discount": ["discount", "discount rate", "discount percent", "markdown"],
    "orderDate": ["order date", "date", "transaction date", "sale date", "purchase date"],
    "product": ["product", "product name", "item", "item name"],
    "category": ["category", "product category", "department"],
    "subCategory": ["sub category", "subcategory", "product subcategory"],
    "region": ["region", "sales region", "territory"],
    "customer": ["customer", "customer name", "client"],
    "segment": ["segment", "customer segment", "customer type"],
}

CANONICAL_COLUMNS = {
    "sales": "Sales",
    "profit": "Profit",
    "quantity": "Quantity",
    "discount": "Discount",
    "orderDate": "Order Date",
    "product": "Product",
    "category": "Category",
    "subCategory": "Sub-Category",
    "region": "Region",
    "customer": "Customer",
    "segment": "Segment",
}

REQUIRED_FIELDS = {"sales", "profit"}
NUMERIC_FIELDS = {"sales", "profit", "quantity", "discount"}
RISK_FEATURES = [
    "Sales",
    "Discount",
    "Quantity",
    "Region",
    "Category",
    "Sub-Category",
    "Segment",
    "Order Month",
]


class ProcessRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1)
    mapping: dict[str, str] = Field(default_factory=dict)


class AnalyzeRequest(BaseModel):
    rows: list[dict[str, Any]]


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1)
    transaction: dict[str, Any]


def _authorize_service(x_service_token: str | None) -> None:
    expected_token = os.getenv("PYTHON_API_TOKEN")
    if expected_token and x_service_token != expected_token:
        raise HTTPException(status_code=401, detail="Invalid service token.")


def _normalized_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _parse_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value) if pd.notna(value) else None
    normalized = str(value).replace("$", "").replace("%", "").replace(",", "").strip()
    if not normalized:
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


def _discount_as_percent(value: Any) -> float | None:
    """Normalize fractional discounts (0.1) to the UI/model percentage scale (10)."""
    parsed = _parse_number(value)
    if parsed is not None and 0 <= parsed <= 1:
        return parsed * 100
    return parsed


def suggest_mapping(columns: list[str]) -> dict[str, str]:
    normalized_columns = {_normalized_name(column): column for column in columns}
    suggestions: dict[str, str] = {}
    for field, aliases in FIELD_ALIASES.items():
        normalized_aliases = {_normalized_name(alias) for alias in aliases}
        normalized_aliases.add(_normalized_name(field))
        normalized_aliases.add(_normalized_name(CANONICAL_COLUMNS[field]))
        for normalized, source in normalized_columns.items():
            if normalized in normalized_aliases:
                suggestions[field] = source
                break
    return suggestions


def process_rows(rows: list[dict[str, Any]], mapping: dict[str, str] | None = None) -> dict[str, Any]:
    if not rows:
        raise ValueError("The dataset contains no rows.")

    source_columns = list(dict.fromkeys(str(column) for row in rows for column in row))
    selected_mapping = {**suggest_mapping(source_columns), **(mapping or {})}
    selected_mapping = {
        field: source
        for field, source in selected_mapping.items()
        if field in CANONICAL_COLUMNS and source in source_columns
    }

    missing_fields = sorted(REQUIRED_FIELDS.difference(selected_mapping))
    if missing_fields:
        labels = ", ".join(CANONICAL_COLUMNS[field] for field in missing_fields)
        raise ValueError(f"Map the required column(s) before processing: {labels}.")

    normalized_rows: list[dict[str, Any]] = []
    invalid_required_values = defaultdict(int)
    for row in rows:
        normalized: dict[str, Any] = {}
        for field, output_column in CANONICAL_COLUMNS.items():
            source = selected_mapping.get(field)
            value = row.get(source) if source else None
            if field in NUMERIC_FIELDS:
                parsed_value = _parse_number(value)
                if field == "discount":
                    parsed_value = _discount_as_percent(value)
                normalized[output_column] = parsed_value
                if field in REQUIRED_FIELDS and parsed_value is None:
                    invalid_required_values[output_column] += 1
            elif field == "orderDate":
                parsed_date = pd.to_datetime(value, errors="coerce")
                normalized[output_column] = (
                    parsed_date.isoformat() if pd.notna(parsed_date) else None
                )
            else:
                fallback = {
                    "product": "Unspecified Product",
                    "category": "Uncategorized",
                    "subCategory": "General",
                    "region": "Unassigned",
                    "customer": "Unknown Customer",
                    "segment": "General",
                }.get(field, "")
                normalized[output_column] = str(value).strip() if value is not None and str(value).strip() else fallback
        normalized_rows.append(normalized)

    if invalid_required_values:
        invalid_summary = ", ".join(
            f"{count} invalid or empty {column} value(s)"
            for column, count in invalid_required_values.items()
        )
        raise ValueError(f"Required numeric fields contain invalid values: {invalid_summary}.")

    return {"rows": normalized_rows, "mapping": selected_mapping}


def analyze_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_sales = sum(_parse_number(row.get("Sales")) or 0 for row in rows)
    total_profit = sum(_parse_number(row.get("Profit")) or 0 for row in rows)
    loss_rows = [row for row in rows if (_parse_number(row.get("Profit")) or 0) < 0]
    total_loss_amount = sum(abs(_parse_number(row.get("Profit")) or 0) for row in loss_rows)
    total_orders = len(rows)
    average_discount = (
        sum(_discount_as_percent(row.get("Discount")) or 0 for row in rows) / total_orders
        if total_orders
        else 0
    )
    discount_profit_pairs = [
        (_discount_as_percent(row.get("Discount")), _parse_number(row.get("Profit")))
        for row in rows
    ]
    discount_profit_pairs = [pair for pair in discount_profit_pairs if None not in pair]
    discount_profit_correlation = None
    if len(discount_profit_pairs) >= 2:
        discount_profit_correlation = pd.DataFrame(
            discount_profit_pairs, columns=["discount", "profit"]
        ).corr().iloc[0, 1]
        if pd.isna(discount_profit_correlation):
            discount_profit_correlation = None
    discount_bands: dict[str, dict[str, float]] = defaultdict(lambda: {"sales": 0, "profit": 0, "count": 0})
    discounted_transactions = 0
    for row in rows:
        discount = _discount_as_percent(row.get("Discount"))
        profit = _parse_number(row.get("Profit"))
        sales = _parse_number(row.get("Sales"))
        if discount is None or profit is None:
            continue
        if discount > 0:
            discounted_transactions += 1
        band_floor = int(discount // 10) * 10
        band_label = f"{band_floor}-{band_floor + 10}%" if band_floor < 100 else "100%+"
        discount_bands[band_label]["sales"] += sales or 0
        discount_bands[band_label]["profit"] += profit
        discount_bands[band_label]["count"] += 1
    loss_rate = len(loss_rows) / total_orders * 100 if total_orders else 0
    profit_margin = total_profit / total_sales * 100 if total_sales else 0

    monthly: dict[str, dict[str, float]] = defaultdict(lambda: {"sales": 0, "profit": 0})
    products: dict[str, dict[str, float]] = defaultdict(lambda: {"sales": 0, "profit": 0, "quantity": 0})
    product_losses: dict[str, dict[str, float]] = defaultdict(lambda: {"lossCount": 0, "lossAmount": 0})
    regions: dict[str, dict[str, float]] = defaultdict(lambda: {"sales": 0, "profit": 0, "losses": 0, "lossAmount": 0, "count": 0})
    categories: dict[str, dict[str, float]] = defaultdict(lambda: {"sales": 0, "profit": 0, "lossCount": 0, "lossAmount": 0})
    customers: dict[str, dict[str, float]] = defaultdict(lambda: {"sales": 0, "profit": 0})

    for row in rows:
        sales = _parse_number(row.get("Sales")) or 0
        profit = _parse_number(row.get("Profit")) or 0
        quantity = _parse_number(row.get("Quantity")) or 0
        date_value = row.get("Order Date")
        date = pd.to_datetime(date_value, errors="coerce")
        if pd.notna(date):
            month_key = date.strftime("%Y-%m")
            monthly[month_key]["sales"] += sales
            monthly[month_key]["profit"] += profit

        product = str(row.get("Product") or "Unspecified Product")
        products[product]["sales"] += sales
        products[product]["profit"] += profit
        products[product]["quantity"] += quantity
        if profit < 0:
            product_losses[product]["lossCount"] += 1
            product_losses[product]["lossAmount"] += abs(profit)

        region = str(row.get("Region") or "Unassigned")
        regions[region]["sales"] += sales
        regions[region]["profit"] += profit
        regions[region]["count"] += 1
        if profit < 0:
            regions[region]["losses"] += 1
            regions[region]["lossAmount"] += abs(profit)

        category = str(row.get("Category") or "Uncategorized")
        categories[category]["sales"] += sales
        categories[category]["profit"] += profit
        if profit < 0:
            categories[category]["lossCount"] += 1
            categories[category]["lossAmount"] += abs(profit)

        customer = str(row.get("Customer") or "Unknown Customer")
        customers[customer]["sales"] += sales
        customers[customer]["profit"] += profit

    def rounded(value: float) -> float:
        return round(float(value), 2)

    product_items = [
        {"product": name, **{key: rounded(value) for key, value in values.items()}}
        for name, values in products.items()
    ]
    top_profitable = sorted(product_items, key=lambda item: item["profit"], reverse=True)[:5]
    top_sales = sorted(product_items, key=lambda item: item["sales"], reverse=True)[:5]
    top_losses = sorted(
        (item for item in product_items if item["profit"] < 0),
        key=lambda item: item["profit"],
    )[:5]
    products_with_largest_transaction_losses = sorted(
        [
            {
                "product": name,
                "lossCount": int(values["lossCount"]),
                "lossAmount": rounded(values["lossAmount"]),
                "netProfit": rounded(products[name]["profit"]),
            }
            for name, values in product_losses.items()
        ],
        key=lambda item: item["lossAmount"],
        reverse=True,
    )[:5]
    regional = [
        {
            "region": name,
            "sales": rounded(values["sales"]),
            "profit": rounded(values["profit"]),
            "lossRate": round(values["losses"] / values["count"] * 100, 1) if values["count"] else 0,
            "lossAmount": rounded(values["lossAmount"]),
        }
        for name, values in regions.items()
    ]
    category_performance = [
        {
            "category": name,
            "sales": rounded(values["sales"]),
            "profit": rounded(values["profit"]),
            "lossCount": int(values["lossCount"]),
            "lossAmount": rounded(values["lossAmount"]),
        }
        for name, values in categories.items()
    ]
    customer_insights = [
        {
            "customer": name,
            "sales": rounded(values["sales"]),
            "profit": rounded(values["profit"]),
        }
        for name, values in customers.items()
    ]

    sorted_months = sorted(monthly.items())
    period_change = {"sales": None, "profit": None, "currentMonth": None, "previousMonth": None}
    if len(sorted_months) >= 2:
        (previous_month, previous_values), (current_month, current_values) = sorted_months[-2:]
        period_change = {
            "sales": round((current_values["sales"] - previous_values["sales"]) / abs(previous_values["sales"]) * 100, 1)
            if previous_values["sales"] else None,
            "profit": round((current_values["profit"] - previous_values["profit"]) / abs(previous_values["profit"]) * 100, 1)
            if previous_values["profit"] else None,
            "currentMonth": current_month,
            "previousMonth": previous_month,
        }

    return {
        "summary": {
            "totalSales": rounded(total_sales),
            "totalProfit": rounded(total_profit),
            "profitMargin": rounded(profit_margin),
            "totalOrders": total_orders,
            "lossMakingTransactions": len(loss_rows),
            "lossRate": rounded(loss_rate),
            "averageDiscount": rounded(average_discount),
            "totalLossAmount": rounded(total_loss_amount),
            "lossMakingProducts": len([item for item in product_items if item["profit"] < 0]),
            "discountProfitCorrelation": rounded(discount_profit_correlation) if discount_profit_correlation is not None else None,
            "discountProfitObservations": len(discount_profit_pairs),
            "discountedTransactions": discounted_transactions,
            "periodChange": period_change,
        },
        "trend": [
            {"month": month, "sales": rounded(values["sales"]), "profit": rounded(values["profit"])}
            for month, values in sorted_months[-6:]
        ],
        "salesVsProfit": [
            {"name": "Sales", "value": rounded(total_sales)},
            {"name": "Profit", "value": rounded(total_profit)},
        ],
        "topProfitableProducts": top_profitable,
        "topSalesProducts": top_sales,
        "discountProfitByBand": [
            {
                "band": band,
                "profitMargin": rounded(values["profit"] / values["sales"] * 100) if values["sales"] else None,
                "transactions": int(values["count"]),
            }
            for band, values in sorted(discount_bands.items(), key=lambda item: int(item[0].split("-")[0].split("%")[0]))
        ],
        "topLossProducts": top_losses,
        "productsWithLargestTransactionLosses": products_with_largest_transaction_losses,
        "regionalPerformance": sorted(regional, key=lambda item: item["sales"], reverse=True),
        "categoryPerformance": sorted(category_performance, key=lambda item: item["sales"], reverse=True),
        "customerInsights": sorted(customer_insights, key=lambda item: item["sales"], reverse=True)[:6],
        "alerts": [
            f"{len(loss_rows)} transactions are currently unprofitable.",
            f"Average discount sits at {average_discount:.1f}%, limiting margin quality.",
            f"{top_losses[0]['product'] if top_losses else 'Key products'} is contributing the largest drag on profit.",
        ],
    }


def predict_risk(rows: list[dict[str, Any]], transaction: dict[str, Any]) -> dict[str, Any]:
    training = pd.DataFrame(rows)
    if "Profit" not in training:
        raise ValueError("Risk prediction requires rows with a Profit field.")
    if "Discount" in training:
        training["Discount"] = training["Discount"].map(_discount_as_percent)
    training["Loss_Target"] = pd.to_numeric(training["Profit"], errors="coerce").lt(0).astype(int)
    class_counts = training["Loss_Target"].value_counts()
    if len(training) < 30 or len(class_counts) != 2 or int(class_counts.min()) < 5:
        raise ValueError(
            "Risk prediction needs at least 30 rows and 5 examples of both profitable and loss-making transactions."
        )

    if "Order Date" in training:
        training["Order Month"] = pd.to_datetime(training["Order Date"], errors="coerce").dt.month
    feature_columns = [
        column for column in RISK_FEATURES
        if column in training and training[column].nunique(dropna=True) > 1
    ]
    if not feature_columns:
        raise ValueError("No varying transaction fields are available for model training.")

    features = training[feature_columns].copy()
    labels = training["Loss_Target"]
    numeric_features = [column for column in feature_columns if pd.api.types.is_numeric_dtype(features[column])]
    categorical_features = [column for column in feature_columns if column not in numeric_features]
    transformers = []
    if numeric_features:
        transformers.append(
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_features)
        )
    if categorical_features:
        transformers.append(
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical_features)
        )

    model = Pipeline([
        ("preprocessor", ColumnTransformer(transformers=transformers)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    train_indices, validation_indices = train_test_split(
        training.index,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    model.fit(features.loc[train_indices], labels.loc[train_indices])
    validation_features = features.loc[validation_indices]
    validation_labels = labels.loc[validation_indices]
    validation_probabilities = model.predict_proba(validation_features)[:, list(model.classes_).index(1)]
    validation_predictions = model.predict(validation_features)

    input_row: dict[str, Any] = {}
    input_aliases = {
        "Sales": "sales",
        "Discount": "discount",
        "Quantity": "quantity",
        "Region": "region",
        "Category": "category",
        "Sub-Category": "subCategory",
        "Segment": "segment",
        "Order Month": "orderMonth",
    }
    for column in feature_columns:
        alias = input_aliases.get(column, column)
        value = transaction.get(alias, transaction.get(column))
        if value is None and column == "Category":
            matching_product = next(
                (row for row in rows if str(row.get("Product", "")).lower() == str(transaction.get("product", "")).lower()),
                None,
            )
            value = matching_product.get("Category") if matching_product else None
        input_row[column] = _parse_number(value) if column in numeric_features else value
    probability = float(model.predict_proba(pd.DataFrame([input_row]))[0][list(model.classes_).index(1)] * 100)
    classification = "High Risk" if probability >= 70 else "Medium Risk" if probability >= 45 else "Low Risk"

    return {
        "probability": round(probability, 1),
        "classification": classification,
        "riskIndicator": "High" if classification == "High Risk" else "Moderate" if classification == "Medium Risk" else "Lower",
        "explanation": f"The dataset-trained model estimates {probability:.1f}% loss risk from the supplied transaction fields.",
        "validation": {
            "accuracy": round(float(accuracy_score(validation_labels, validation_predictions)), 3),
            "rocAuc": round(float(roc_auc_score(validation_labels, validation_probabilities)), 3),
            "trainingRows": len(train_indices),
            "validationRows": len(validation_indices),
            "historicalLossRate": round(float(labels.mean() * 100), 1),
        },
    }


@app.get("/health")
def health(x_service_token: str | None = Header(default=None)) -> dict[str, str]:
    _authorize_service(x_service_token)
    return {"status": "ok", "service": "python"}


@app.post("/v1/process")
def process_dataset(
    request: ProcessRequest,
    x_service_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize_service(x_service_token)
    try:
        processed = process_rows(request.rows, request.mapping)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {**processed, "analytics": analyze_rows(processed["rows"])}


@app.post("/v1/analyze")
def analyze_dataset(
    request: AnalyzeRequest,
    x_service_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize_service(x_service_token)
    return analyze_rows(request.rows)


@app.post("/v1/predict")
def predict_dataset_risk(
    request: PredictRequest,
    x_service_token: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize_service(x_service_token)
    try:
        prediction = predict_risk(request.rows, request.transaction)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"prediction": prediction}
