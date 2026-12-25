
import hashlib
import io
import os
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from services.gemini_service import get_gemini_business_insights


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ProfitLeak_AI_Cleaned.csv"
MODEL_PATH = BASE_DIR / "trained_model.pkl"
UNMAPPED_COLUMN = "(Not mapped)"

FIELD_ALIASES = {
    "Sales": [
        "sales", "revenue", "net sales", "gross sales", "amount",
        "turnover", "total revenue", "total sales", "sales amount",
        "order value", "line total", "extended price"
    ],
    "Profit": [
        "profit", "net profit", "profit amount", "gross profit",
        "profit loss", "profit and loss", "net income", "earnings"
    ],
    "Order.Date": [
        "order date", "date", "transaction date", "sale date",
        "purchase date", "invoice date", "created at", "date ordered"
    ],
    "Order.ID": [
        "order id", "transaction id", "invoice id", "order number",
        "invoice number", "receipt number", "transaction number"
    ],
    "Product.ID": [
        "product id", "sku", "sku id", "item id", "product code",
        "item code", "stock keeping unit"
    ],
    "Product.Name": [
        "product name", "item name", "product description",
        "item description", "product", "item"
    ],
    "Category": ["category", "product category", "department", "product type"],
    "Sub.Category": [
        "sub category",
        "subcategory",
        "product subcategory",
        "product sub category"
    ],
    "Region": ["region", "sales region", "territory"],
    "State": ["state", "province", "county"],
    "City": ["city", "town", "locality"],
    "Country": ["country", "nation"],
    "Discount": ["discount", "discount rate", "discount percent", "markdown"],
    "Quantity": ["quantity", "qty", "units", "units sold", "items sold"],
    "Segment": ["segment", "customer segment", "customer type"],
    "Market": ["market", "sales market", "market name"],
    "Market2": ["market2", "market group"],
    "Ship.Mode": ["ship mode", "shipping mode", "delivery mode"],
    "Order.Priority": ["order priority", "priority"],
    "Year": ["year", "order year", "sales year"],
    "weeknum": ["weeknum", "week number", "week"]
}

NUMERIC_FIELDS = {
    "Sales",
    "Profit",
    "Discount",
    "Quantity",
    "Year",
    "weeknum"
}
REQUIRED_FIELDS = {"Sales", "Profit"}
RISK_FEATURE_FIELDS = [
    "Category",
    "Sub.Category",
    "Region",
    "State",
    "City",
    "Country",
    "Discount",
    "Quantity",
    "Segment",
    "Market",
    "Market2",
    "Ship.Mode",
    "Order.Priority",
    "Sales",
    "Year",
    "weeknum"
]
EXCLUDED_RISK_FEATURE_FIELDS = {"Order.ID", "Product.ID", "Product.Name"}

st.set_page_config(
    page_title="ProfitLeak AI | Business Intelligence",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM STYLING
# ==========================================

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.15);
    }

    .main-subtitle {
        color: #9CA3AF;
        font-size: 15px;
        margin-bottom: 25px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 26px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. DATA AND MODEL LOADING
# ==========================================

@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        return None

    data = pd.read_csv(DATA_PATH)

    # Convert date column if available
    if "Order.Date" in data.columns:
        data["Order.Date"] = pd.to_datetime(
            data["Order.Date"],
            errors="coerce"
        )

    return data


@st.cache_data
def load_uploaded_data(file_bytes, file_name, sheet_name=None):
    file_stream = io.BytesIO(file_bytes)
    if file_name.lower().endswith(".csv"):
        return pd.read_csv(file_stream)

    engine = "openpyxl" if file_name.lower().endswith(".xlsx") else "xlrd"
    return pd.read_excel(
        file_stream,
        sheet_name=sheet_name,
        engine=engine
    )


@st.cache_data
def get_excel_sheet_names(file_bytes, file_name):
    engine = "openpyxl" if file_name.lower().endswith(".xlsx") else "xlrd"
    workbook = pd.ExcelFile(
        io.BytesIO(file_bytes),
        engine=engine
    )
    return workbook.sheet_names


def normalize_column_name(value):
    return "".join(character for character in str(value).lower() if character.isalnum())


def suggest_column_mapping(source_columns):
    normalized_columns = {
        column: normalize_column_name(column)
        for column in source_columns
    }
    candidates = []

    for field, aliases in FIELD_ALIASES.items():
        field_aliases = {
            normalize_column_name(alias)
            for alias in [field, *aliases]
            if normalize_column_name(alias)
        }

        for source_column, normalized_source in normalized_columns.items():
            if not normalized_source:
                continue

            if normalized_source in field_aliases:
                candidates.append((3, 1.0, field, source_column))
                continue

            contained_aliases = [
                alias for alias in field_aliases
                if len(alias) >= 5
                and (alias in normalized_source or normalized_source in alias)
            ]
            if contained_aliases:
                score = max(
                    min(len(alias), len(normalized_source))
                    / max(len(alias), len(normalized_source))
                    for alias in contained_aliases
                )
                if score >= 0.65:
                    candidates.append((2, score, field, source_column))
                continue

            similar_aliases = [
                SequenceMatcher(None, normalized_source, alias).ratio()
                for alias in field_aliases
            ]
            similarity = max(similar_aliases, default=0.0)
            if similarity >= 0.86 and min(len(normalized_source), 5) >= 5:
                candidates.append((1, similarity, field, source_column))

    mapping = {field: None for field in FIELD_ALIASES}
    assigned_fields = set()
    assigned_sources = set()
    for _, _, field, source_column in sorted(
        candidates,
        key=lambda item: (item[0], item[1]),
        reverse=True
    ):
        if field in assigned_fields or source_column in assigned_sources:
            continue
        mapping[field] = source_column
        assigned_fields.add(field)
        assigned_sources.add(source_column)

    return mapping


def prepare_mapped_data(source_df, mapping):
    mapped_df = pd.DataFrame(index=source_df.index)
    validation_rows = []
    errors = []

    mapped_sources = [
        source for source in mapping.values()
        if source is not None
    ]
    duplicate_sources = sorted({
        source for source in mapped_sources
        if mapped_sources.count(source) > 1
    })
    if duplicate_sources:
        errors.append(
            "Each source column can map to only one field. "
            f"Duplicate mappings: {duplicate_sources}"
        )

    for field, source in mapping.items():
        if source is None:
            if field in REQUIRED_FIELDS:
                errors.append(f"Map a source column to required field '{field}'.")
            continue

        values = source_df[source]
        invalid_count = 0

        if field in NUMERIC_FIELDS:
            cleaned_values = values.astype("string").str.replace(
                r"[$,]",
                "",
                regex=True
            ).str.strip()
            parsed_values = pd.to_numeric(cleaned_values, errors="coerce")
            invalid_values = (
                values.notna()
                & cleaned_values.ne("")
                & parsed_values.isna()
            )
            invalid_count = int(invalid_values.sum())
            mapped_df[field] = parsed_values
        elif field == "Order.Date":
            parsed_values = pd.to_datetime(
                values,
                errors="coerce",
                format="mixed"
            )
            non_empty_values = (
                values.notna()
                & values.astype("string").str.strip().ne("")
            )
            invalid_values = non_empty_values & parsed_values.isna()
            invalid_count = int(invalid_values.sum())
            mapped_df[field] = parsed_values
        else:
            mapped_df[field] = values

        if invalid_count:
            errors.append(
                f"'{source}' has {invalid_count:,} non-empty value(s) "
                f"that cannot be converted to '{field}'."
            )

        validation_rows.append({
            "Dashboard field": field,
            "Source column": source,
            "Detected type": str(values.dtype),
            "Validated type": str(mapped_df[field].dtype),
            "Missing values": int(mapped_df[field].isna().sum()),
            "Invalid values": invalid_count
        })

    missing_value_rows = mapped_df[list(REQUIRED_FIELDS)].isna().any(axis=1) if REQUIRED_FIELDS.issubset(mapped_df.columns) else pd.Series(dtype=bool)
    if REQUIRED_FIELDS.issubset(mapped_df.columns):
        valid_row_count = int((~missing_value_rows).sum())
        if valid_row_count == 0:
            errors.append(
                "No rows have valid numeric values for both Sales and Profit."
            )
        elif missing_value_rows.any():
            mapped_df = mapped_df.loc[~missing_value_rows].copy()

    return mapped_df, pd.DataFrame(validation_rows), errors


@st.cache_resource(show_spinner=False)
def train_uploaded_risk_model(training_df, dataset_signature):
    del dataset_signature

    model_data = training_df.reset_index(drop=True).copy()
    model_data["Loss_Target"] = (model_data["Profit"] < 0).astype(int)
    class_counts = model_data["Loss_Target"].value_counts()
    if len(class_counts) != 2:
        raise ValueError(
            "Risk prediction needs both profitable and loss-making rows. "
            "The uploaded Profit column currently contains only one class."
        )
    if len(model_data) < 30 or int(class_counts.min()) < 5:
        raise ValueError(
            "Risk prediction needs at least 30 valid rows and at least "
            "5 examples of both profitable and loss-making transactions. "
            f"Current data: {len(model_data):,} rows, class counts "
            f"{class_counts.to_dict()}."
        )

    if "Order.Date" in model_data.columns:
        order_dates = pd.to_datetime(
            model_data["Order.Date"],
            errors="coerce"
        )
        model_data["Order_Month"] = order_dates.dt.month
        model_data["Order_DayOfWeek"] = order_dates.dt.day_of_week

    feature_columns = [
        column for column in [
            *RISK_FEATURE_FIELDS,
            "Order_Month",
            "Order_DayOfWeek"
        ]
        if column in model_data.columns
        and column not in EXCLUDED_RISK_FEATURE_FIELDS
        and model_data[column].nunique(dropna=True) > 1
    ]
    if not feature_columns:
        raise ValueError(
            "No usable prediction inputs were found. Map at least one "
            "non-constant product, order, or market field."
        )

    X = model_data[feature_columns].copy()
    y = model_data["Loss_Target"]
    numeric_features = [
        column for column in feature_columns
        if pd.api.types.is_numeric_dtype(X[column])
    ]
    categorical_features = [
        column for column in feature_columns
        if column not in numeric_features
    ]

    transformers = []
    if numeric_features:
        transformers.append((
            "numeric",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ))
    if categorical_features:
        transformers.append((
            "categorical",
            Pipeline(steps=[
                ("imputer", SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=True
                ))
            ]),
            categorical_features
        ))

    preprocessor = ColumnTransformer(transformers=transformers)
    risk_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ])

    if "Order.ID" in model_data.columns:
        groups = model_data["Order.ID"].fillna(
            model_data.index.to_series().astype(str)
        )
        split_found = False
        for random_state in range(42, 62):
            splitter = GroupShuffleSplit(
                n_splits=1,
                test_size=0.2,
                random_state=random_state
            )
            train_indices, test_indices = next(
                splitter.split(X, y, groups=groups)
            )
            if (
                y.iloc[train_indices].nunique() == 2
                and y.iloc[test_indices].nunique() == 2
            ):
                split_found = True
                break

        if not split_found:
            raise ValueError(
                "Could not create an order-separated validation split "
                "containing both outcome classes. Upload more orders with "
                "both profitable and loss-making examples."
            )
    else:
        train_indices, test_indices = train_test_split(
            model_data.index,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
    y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]
    risk_pipeline.fit(X_train, y_train)

    predictions = risk_pipeline.predict(X_test)
    loss_probabilities = risk_pipeline.predict_proba(X_test)[
        :, list(risk_pipeline.classes_).index(1)
    ]
    return {
        "model": risk_pipeline,
        "feature_columns": feature_columns,
        "accuracy": accuracy_score(y_test, predictions),
        "roc_auc": roc_auc_score(y_test, loss_probabilities),
        "training_rows": len(X_train),
        "validation_rows": len(X_test),
        "split_method": (
            "order-separated"
            if "Order.ID" in model_data.columns
            else "stratified random"
        )
    }


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


def get_model_contributions(model_pipeline, input_data):
    preprocessor = model_pipeline.named_steps.get("preprocessor")
    classifier = model_pipeline.named_steps.get("classifier")
    if (
        preprocessor is None
        or classifier is None
        or not hasattr(classifier, "coef_")
    ):
        return pd.DataFrame()

    transformed = preprocessor.transform(input_data)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    encoded_names = preprocessor.get_feature_names_out()
    encoded_contributions = transformed[0] * classifier.coef_[0]
    source_columns = sorted(input_data.columns, key=len, reverse=True)
    grouped_contributions = {}

    for encoded_name, contribution in zip(
        encoded_names,
        encoded_contributions
    ):
        _, separator, feature_name = encoded_name.partition("__")
        feature_name = feature_name if separator else encoded_name
        source_column = next(
            (
                column for column in source_columns
                if feature_name == column
                or feature_name.startswith(f"{column}_")
            ),
            feature_name
        )
        grouped_contributions[source_column] = (
            grouped_contributions.get(source_column, 0.0)
            + float(contribution)
        )

    contribution_rows = []
    for feature, contribution in grouped_contributions.items():
        if abs(contribution) <= 1e-8:
            continue

        input_value = input_data.iloc[0][feature]
        display_feature = feature
        if (
            isinstance(input_value, str)
            and feature not in {"Order_Month", "Order_DayOfWeek"}
        ):
            display_feature = f"{feature}: {input_value}"

        contribution_rows.append({
            "Model factor": display_feature,
            "Contribution toward loss": contribution,
            "Magnitude": abs(contribution)
        })

    return (
        pd.DataFrame(contribution_rows)
        .nlargest(6, "Magnitude")
        .sort_values("Contribution toward loss")
    )


bundled_df = load_data()
model = load_model()


# ==========================================
# 4. HEADER
# ==========================================

st.title("📉 ProfitLeak AI")

st.markdown(
    '<p class="main-subtitle">'
    'Business Intelligence Investigator | '
    'Profitability Analytics | Machine Learning | AI Insights'
    '</p>',
    unsafe_allow_html=True
)

st.sidebar.subheader("Data source")
data_source = st.sidebar.radio(
    "Choose a dataset",
    ["Bundled sample", "Upload a dataset"],
    key="data_source_mode"
)

uploaded_source_df = None
mapping_report = pd.DataFrame()
available_extra_filter_sources = []
default_extra_filter_sources = []
is_uploaded_dataset = data_source == "Upload a dataset"
dataset_label = "Bundled sample"

if is_uploaded_dataset:
    uploaded_file = st.sidebar.file_uploader(
        "Upload a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Upload .csv, .xlsx, or .xls data. Excel files can contain multiple sheets."
    )

    if uploaded_file is None:
        st.info("Upload a CSV or .xlsx file to start analyzing your own data.")
        st.stop()

    uploaded_bytes = uploaded_file.getvalue()
    upload_signature = hashlib.sha256(uploaded_bytes).hexdigest()[:16]
    sheet_name = None

    if uploaded_file.name.lower().endswith((".xlsx", ".xls")):
        try:
            sheet_names = get_excel_sheet_names(
                uploaded_bytes,
                uploaded_file.name
            )
        except Exception as error:
            st.error(f"Could not read the Excel workbook: {error}")
            st.stop()

        if not sheet_names:
            st.error("The Excel workbook does not contain any worksheets.")
            st.stop()

        sheet_name = st.sidebar.selectbox(
            "Worksheet",
            options=sheet_names,
            key=f"upload_sheet_{upload_signature}"
        )

    dataset_signature = f"upload:{upload_signature}:{sheet_name or ''}"
    try:
        uploaded_source_df = load_uploaded_data(
            uploaded_bytes,
            uploaded_file.name,
            sheet_name
        )
    except Exception as error:
        st.error(f"Could not read '{uploaded_file.name}': {error}")
        st.stop()

    if uploaded_source_df.empty:
        st.error("The selected file or worksheet contains no data rows.")
        st.stop()

    if uploaded_source_df.columns.duplicated().any():
        duplicate_columns = uploaded_source_df.columns[
            uploaded_source_df.columns.duplicated()
        ].tolist()
        st.error(
            "Column names must be unique before mapping. "
            f"Duplicates found: {duplicate_columns}"
        )
        st.stop()

    suggested_mapping = suggest_column_mapping(uploaded_source_df.columns)
    column_mapping = {}
    st.subheader("Map your uploaded columns")
    st.caption(
        "Suggestions are based on column names and may not recognize every "
        "business-specific label. Choose the matching source column manually "
        "when a field says “Not mapped.” Only Sales and Profit are required; "
        "unmapped fields can still be added as dashboard filters."
    )

    with st.expander("Preview uploaded source data", expanded=True):
        st.dataframe(
            uploaded_source_df.head(10),
            width="stretch",
            hide_index=True
        )

        source_profile = pd.DataFrame({
            "Source column": uploaded_source_df.columns,
            "Detected type": [
                str(uploaded_source_df[column].dtype)
                for column in uploaded_source_df.columns
            ],
            "Example values": [
                ", ".join(
                    uploaded_source_df[column]
                    .dropna()
                    .astype(str)
                    .head(3)
                    .tolist()
                )
                for column in uploaded_source_df.columns
            ]
        })
        st.dataframe(
            source_profile,
            width="stretch",
            hide_index=True
        )

    mapping_columns = st.columns(2)
    source_options = [
        UNMAPPED_COLUMN,
        *uploaded_source_df.columns.tolist()
    ]
    for field_index, field in enumerate(FIELD_ALIASES):
        suggestion = suggested_mapping[field]
        default_index = (
            source_options.index(suggestion)
            if suggestion in source_options
            else 0
        )
        with mapping_columns[field_index % 2]:
            selected_source = st.selectbox(
                f"{field}{' * (required)' if field in REQUIRED_FIELDS else ''}",
                options=source_options,
                index=default_index,
                key=f"upload_map_{upload_signature}_{field}",
                help=(
                    f"Suggested match: {suggestion}"
                    if suggestion
                    else "No confident header match found. Select the corresponding column."
                )
            )
        column_mapping[field] = (
            None if selected_source == UNMAPPED_COLUMN
            else selected_source
        )

    df, mapping_report, validation_errors = prepare_mapped_data(
        uploaded_source_df,
        column_mapping
    )
    dataset_label = f"Uploaded: {uploaded_file.name}"

    if validation_errors:
        st.error("The uploaded dataset needs attention before analysis:")
        for validation_error in validation_errors:
            st.write(f"- {validation_error}")
        st.subheader("Uploaded data preview")
        st.dataframe(
            uploaded_source_df.head(50),
            width="stretch",
            hide_index=True
        )
        st.stop()

    dropped_rows = len(uploaded_source_df) - len(df)
    if dropped_rows:
        st.warning(
            f"Excluded {dropped_rows:,} row(s) with missing Sales or Profit "
            "values so financial metrics remain valid."
        )

    mapped_source_columns = {
        source for source in column_mapping.values()
        if source is not None
    }
    for source_column in uploaded_source_df.columns:
        if source_column in mapped_source_columns:
            continue

        source_values = uploaded_source_df.loc[df.index, source_column]
        unique_count = source_values.nunique(dropna=True)
        if unique_count < 2:
            continue

        if pd.api.types.is_numeric_dtype(source_values):
            available_extra_filter_sources.append(source_column)
            continue

        if (
            not pd.api.types.is_datetime64_any_dtype(source_values)
            and unique_count <= 1000
        ):
            available_extra_filter_sources.append(source_column)
            if unique_count <= 50:
                default_extra_filter_sources.append(source_column)

    custom_filter_columns = {
        source_column: f"Dataset filter: {source_column}"
        for source_column in available_extra_filter_sources
    }
    for source_column, filter_column in custom_filter_columns.items():
        df[filter_column] = uploaded_source_df.loc[df.index, source_column]

    if "Year" not in df.columns and "Order.Date" in df.columns:
        df["Year"] = df["Order.Date"].dt.year
        mapping_report = pd.concat(
            [
                mapping_report,
                pd.DataFrame([{
                    "Dashboard field": "Year",
                    "Source column": "Derived from Order.Date",
                    "Detected type": "datetime",
                    "Validated type": str(df["Year"].dtype),
                    "Missing values": int(df["Year"].isna().sum()),
                    "Invalid values": 0
                }])
            ],
            ignore_index=True
        )

else:
    dataset_signature = "bundled"
    custom_filter_columns = {}
    df = bundled_df
    if df is None:
        st.error(
            "Bundled dataset not found. Upload a CSV or .xlsx file, "
            "or restore `ProfitLeak_AI_Cleaned.csv`."
        )
        st.stop()
    uploaded_source_df = df

    if not mapping_report.empty:
        mapping_report = pd.DataFrame()


if st.session_state.get("_active_dataset_signature") != dataset_signature:
    for state_key in list(st.session_state):
        if state_key.startswith("filter_"):
            del st.session_state[state_key]
    st.session_state["_active_dataset_signature"] = dataset_signature


# ==========================================
# 5. DATA VALIDATION
# ==========================================

missing_columns = [
    column for column in REQUIRED_FIELDS
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing required fields after mapping: {missing_columns}")
    st.stop()

if df.empty:
    st.warning("The dataset is empty.")
    st.stop()

if is_uploaded_dataset:
    st.success(
        f"Loaded {len(df):,} valid row(s) from {uploaded_file.name}."
    )
    st.info(
        "Dashboard filters are in the sidebar under Business Filters. "
        "Unmapped low-cardinality columns are available as additional "
        "filters; numeric columns can be selected as range filters."
    )


# ==========================================
# 6. SIDEBAR FILTERS
# ==========================================

st.sidebar.title("🔎 Business Filters")

st.sidebar.caption(
    "Filter your dataset to investigate business performance. "
    "Uploaded datasets can add unmapped columns below."
)

filtered_df = df.copy()
valid_order_dates = (
    df["Order.Date"].dropna()
    if "Order.Date" in df.columns
    else pd.Series(dtype="datetime64[ns]")
)
date_filter_key = "filter_order_date"

filter_columns = [
    "Category",
    "Region",
    "Segment",
    "Market",
    "Year"
]

if available_extra_filter_sources:
    selected_extra_filter_sources = st.sidebar.multiselect(
        "Additional dataset filters",
        options=available_extra_filter_sources,
        default=default_extra_filter_sources,
        key=f"extra_filters_{dataset_signature}",
        help=(
            "Choose unmapped columns to expose as dashboard filters. "
            "Categorical fields appear as multi-selects; numeric fields "
            "appear as range sliders."
        )
    )
    enabled_extra_columns = {
        custom_filter_columns[source_column]
        for source_column in selected_extra_filter_sources
    }
    filter_columns.extend(
        custom_filter_columns[source_column]
        for source_column in selected_extra_filter_sources
    )


def reset_filters():
    """Restore every sidebar filter to all available dataset values."""

    for column in filter_columns:

        if column in df.columns:

            st.session_state[f"filter_{column}"] = sorted(
                df[column].dropna().unique().tolist(),
                key=str
            )

    if not valid_order_dates.empty:
        st.session_state[date_filter_key] = (
            valid_order_dates.min().date(),
            valid_order_dates.max().date()
        )

    for source_column, filter_column in custom_filter_columns.items():
        numeric_values = pd.to_numeric(
            df[filter_column],
            errors="coerce"
        ).dropna()
        if not numeric_values.empty and numeric_values.nunique() > 1:
            is_integer = pd.api.types.is_integer_dtype(numeric_values.dtype)
            minimum = numeric_values.min()
            maximum = numeric_values.max()
            st.session_state[
                f"range_{dataset_signature}_{source_column}"
            ] = (
                int(minimum) if is_integer else float(minimum),
                int(maximum) if is_integer else float(maximum)
            )

if not valid_order_dates.empty:
    min_order_date = valid_order_dates.min().date()
    max_order_date = valid_order_dates.max().date()
    if date_filter_key not in st.session_state:
        st.session_state[date_filter_key] = (
            min_order_date,
            max_order_date
        )

    selected_date_range = st.sidebar.date_input(
        "Order date range",
        min_value=min_order_date,
        max_value=max_order_date,
        key=date_filter_key
    )

    if len(selected_date_range) == 2:
        start_date, end_date = selected_date_range
        filtered_df = filtered_df[
            filtered_df["Order.Date"].dt.date.between(
                start_date,
                end_date
            )
        ]
    else:
        st.sidebar.caption("Choose both a start and end date to apply the range.")


for column in filter_columns:

    if column in filtered_df.columns:

        filter_key = f"filter_{column}"
        if column in custom_filter_columns.values():
            source_column = next(
                source
                for source, filter_name in custom_filter_columns.items()
                if filter_name == column
            )
            source_values = pd.to_numeric(
                df[column],
                errors="coerce"
            ).dropna()

            if not source_values.empty and source_values.nunique() > 1:
                minimum = float(source_values.min())
                maximum = float(source_values.max())
                integer_values = pd.api.types.is_integer_dtype(
                    source_values.dtype
                )
                slider_min = int(minimum) if integer_values else minimum
                slider_max = int(maximum) if integer_values else maximum
                slider_step = (
                    1 if integer_values
                    else max((maximum - minimum) / 100, 0.01)
                )
                range_key = (
                    f"range_{dataset_signature}_{source_column}"
                )
                if range_key not in st.session_state:
                    st.session_state[range_key] = (
                        slider_min,
                        slider_max
                    )
                selected_range = st.sidebar.slider(
                    source_column,
                    min_value=slider_min,
                    max_value=slider_max,
                    step=slider_step,
                    key=range_key
                )
                range_mask = pd.to_numeric(
                    filtered_df[column],
                    errors="coerce"
                ).between(*selected_range)
                if selected_range == (slider_min, slider_max):
                    range_mask |= filtered_df[column].isna()
                filtered_df = filtered_df[range_mask]
            else:
                options = sorted(
                    df[column].dropna().unique().tolist(),
                    key=str
                )
                if filter_key not in st.session_state:
                    st.session_state[filter_key] = options
                selected = st.sidebar.multiselect(
                    source_column,
                    options=options,
                    key=filter_key
                )
                filtered_df = (
                    filtered_df[filtered_df[column].isin(selected)]
                    if selected
                    else filtered_df.iloc[0:0]
                )
        else:
            options = sorted(
                df[column].dropna().unique().tolist(),
                key=str
            )
            if filter_key not in st.session_state:
                st.session_state[filter_key] = options
            selected = st.sidebar.multiselect(
                column,
                options=options,
                key=filter_key
            )
            filtered_df = (
                filtered_df[filtered_df[column].isin(selected)]
                if selected
                else filtered_df.iloc[0:0]
            )


# Reset button stays accessible even when filters return zero records.
st.sidebar.button(
    "Reset Filters",
    on_click=reset_filters
)


if filtered_df.empty:

    st.warning(
        "No records match your selected filters. "
        "Use Reset Filters in the sidebar to restore the full dataset."
    )

    st.stop()


st.sidebar.divider()

st.sidebar.metric(
    "Filtered Order-Line Records",
    f"{len(filtered_df):,}"
)


# ==========================================
# 7. BUSINESS METRICS
# ==========================================

total_sales = filtered_df["Sales"].sum()

net_profit = filtered_df["Profit"].sum()


# Individual order-line records
total_records = len(filtered_df)


# Unique customer orders
if "Order.ID" in filtered_df.columns:

    unique_orders = filtered_df["Order.ID"].nunique()

    # Average value of a complete order
    average_order_sales = (
        filtered_df.groupby("Order.ID")["Sales"].sum().mean()
    )

else:

    unique_orders = total_records

    average_order_sales = (
        total_sales / total_records if total_records else 0
    )


# Record-level profitability
loss_records = int(
    (filtered_df["Profit"] < 0).sum()
)

profitable_records = int(
    (filtered_df["Profit"] > 0).sum()
)

break_even_records = int(
    (filtered_df["Profit"] == 0).sum()
)


loss_rate = (
    loss_records / total_records * 100
    if total_records else 0
)


profit_margin = (
    net_profit / total_sales * 100
    if total_sales else 0
)


average_profit_per_record = (
    net_profit / total_records
    if total_records else 0
)


total_loss = abs(
    filtered_df.loc[
        filtered_df["Profit"] < 0,
        "Profit"
    ].sum()
)


# ==========================================
# 8. NAVIGATION
# ==========================================

tabs = st.tabs([
    "📊 Executive Overview",
    "🔍 Leakage Investigation",
    "🤖 ML Risk Prediction",
    "💡 AI Business Analyst",
    "📁 Data Explorer"
])


# ==========================================
# TAB 1: EXECUTIVE OVERVIEW
# ==========================================

with tabs[0]:

    st.header("Executive Business Overview")

    st.caption(
        "Monitor financial performance and identify "
        "the overall health of your business."
    )


    # Financial KPIs
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Sales",
        f"${total_sales:,.2f}"
    )

    col2.metric(
        "Net Profit",
        f"${net_profit:,.2f}"
    )

    col3.metric(
        "Profit Margin",
        f"{profit_margin:.2f}%"
    )

    col4.metric(
        "Loss Rate",
        f"{loss_rate:.2f}%"
    )


    st.divider()


    # Order and record metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Unique Orders",
        f"{unique_orders:,}"
    )

    col2.metric(
        "Order-Line Records",
        f"{total_records:,}"
    )

    col3.metric(
        "Profitable Records",
        f"{profitable_records:,}"
    )

    col4.metric(
        "Total Loss Amount",
        f"${total_loss:,.2f}"
    )


    st.divider()


    # Average metrics
    col1, col2 = st.columns(2)

    col1.metric(
        "Average Order Value",
        f"${average_order_sales:,.2f}"
    )

    col2.metric(
        "Average Profit per Record",
        f"${average_profit_per_record:,.2f}"
    )


    # Profitability breakdown
    st.subheader("Transaction Profitability Breakdown")

    status_df = pd.DataFrame({
        "Status": [
            "Profitable",
            "Loss-Making",
            "Break-Even"
        ],

        "Records": [
            profitable_records,
            loss_records,
            break_even_records
        ]
    })


    fig = px.pie(
        status_df,
        names="Status",
        values="Records",
        hole=0.55,
        title="Distribution of Profitability Records"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


    st.divider()


    # Category performance
    st.subheader("Category Profitability")

    if "Sub.Category" in filtered_df.columns:

        category_summary = (
            filtered_df.groupby("Sub.Category")
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum")
            )
            .reset_index()
            .sort_values("Profit", ascending=True)
        )


        fig = px.bar(
            category_summary,
            x="Profit",
            y="Sub.Category",
            orientation="h",
            color="Profit",
            color_continuous_scale="RdYlGn",
            title="Net Profit by Sub-Category",
            labels={
                "Profit": "Net Profit ($)",
                "Sub.Category": "Sub-Category"
            }
        )


        fig.add_vline(
            x=0,
            line_dash="dash",
            line_color="white"
        )


        fig.update_layout(
            height=550,
            coloraxis_showscale=False
        )


        st.plotly_chart(
            fig,
            width="stretch"
        )

    product_group_columns = [
        column for column in ["Product.ID", "Product.Name"]
        if column in filtered_df.columns
    ]

    if product_group_columns:
        st.subheader("Top and worst-performing products")
        st.caption(
            "Ranked by total net profit. Product ID and name are both "
            "shown because the source data does not map them one-to-one."
        )

        product_summary = (
            filtered_df.assign(Is_Loss=filtered_df["Profit"] < 0)
            .groupby(product_group_columns, dropna=False)
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum"),
                Records=("Profit", "count"),
                Loss_Records=("Is_Loss", "sum")
            )
            .reset_index()
        )
        product_summary["Loss_Rate"] = (
            product_summary["Loss_Records"]
            / product_summary["Records"]
            * 100
        )

        top_products, worst_products = st.columns(2)
        with top_products:
            st.markdown("**Most profitable**")
            st.dataframe(
                product_summary.nlargest(10, "Profit"),
                width="stretch",
                hide_index=True,
                column_config={
                    "Sales": st.column_config.NumberColumn(
                        format="$%.2f"
                    ),
                    "Profit": st.column_config.NumberColumn(
                        format="$%.2f"
                    ),
                    "Loss_Rate": st.column_config.NumberColumn(
                        "Loss rate",
                        format="%.1f%%"
                    )
                }
            )

        with worst_products:
            st.markdown("**Lowest net profit**")
            st.dataframe(
                product_summary.nsmallest(10, "Profit"),
                width="stretch",
                hide_index=True,
                column_config={
                    "Sales": st.column_config.NumberColumn(
                        format="$%.2f"
                    ),
                    "Profit": st.column_config.NumberColumn(
                        format="$%.2f"
                    ),
                    "Loss_Rate": st.column_config.NumberColumn(
                        "Loss rate",
                        format="%.1f%%"
                    )
                }
            )


    # Monthly trends
    if "Order.Date" in filtered_df.columns:

        st.subheader("Sales and Profit Trends")

        trend_df = filtered_df.dropna(
            subset=["Order.Date"]
        ).copy()


        if not trend_df.empty:

            trend_df["Month"] = (
                trend_df["Order.Date"]
                .dt.to_period("M")
                .astype(str)
            )


            monthly = (
                trend_df.groupby("Month")
                [["Sales", "Profit"]]
                .sum()
                .reset_index()
            )


            # Separate charts provide independent scales.
            sales_col, profit_col = st.columns(2)


            with sales_col:

                sales_fig = px.line(
                    monthly,
                    x="Month",
                    y="Sales",
                    markers=True,
                    title="Monthly Sales"
                )

                sales_fig.update_layout(
                    height=400
                )

                st.plotly_chart(
                    sales_fig,
                    width="stretch"
                )


            with profit_col:

                profit_fig = px.line(
                    monthly,
                    x="Month",
                    y="Profit",
                    markers=True,
                    title="Monthly Profit"
                )

                profit_fig.add_hline(
                    y=0,
                    line_dash="dash"
                )

                profit_fig.update_layout(
                    height=400
                )

                st.plotly_chart(
                    profit_fig,
                    width="stretch"
                )


# ==========================================
# TAB 2: PROFIT LEAKAGE INVESTIGATION
# ==========================================

with tabs[1]:

    st.header("🔍 Profit Leakage Investigation")

    st.markdown(
        "Investigate loss-making business segments "
        "and identify where profitability is declining."
    )


    if "Sub.Category" in filtered_df.columns:

        subcat_summary = (
            filtered_df.groupby("Sub.Category")
            .agg(
                Total_Sales=("Sales", "sum"),

                Net_Profit=("Profit", "sum"),

                Loss_Amount=(
                    "Profit",
                    lambda x: abs(x[x < 0].sum())
                ),

                Loss_Records=(
                    "Profit",
                    lambda x: (x < 0).sum()
                ),

                Total_Records=("Profit", "count")
            )
            .reset_index()
        )


        subcat_summary["Loss_Rate"] = (
            subcat_summary["Loss_Records"]
            / subcat_summary["Total_Records"]
            * 100
        )


        subcat_summary["Profit_Margin"] = (
            subcat_summary["Net_Profit"]
            / subcat_summary["Total_Sales"].replace(0, pd.NA)
            * 100
        )


        st.subheader("Worst Performing Sub-Categories")

        worst = subcat_summary.sort_values(
            "Net_Profit",
            ascending=True
        ).head(10)


        fig = px.bar(
            worst,
            x="Net_Profit",
            y="Sub.Category",
            orientation="h",
            color="Loss_Rate",
            color_continuous_scale="Reds",
            title="Top 10 Sub-Categories by Lowest Net Profit",
            hover_data=[
                "Total_Sales",
                "Loss_Amount",
                "Loss_Records",
                "Loss_Rate"
            ]
        )


        st.plotly_chart(
            fig,
            width="stretch"
        )


        st.subheader("Complete Profitability Report")

        st.dataframe(
            subcat_summary.sort_values(
                "Net_Profit",
                ascending=True
            ),
            width="stretch",
            hide_index=True
        )


        st.download_button(
            "📥 Download Leakage Report",
            data=subcat_summary.to_csv(index=False),
            file_name="profit_leakage_report.csv",
            mime="text/csv"
        )


    # Regional analysis
    if "Region" in filtered_df.columns:

        st.divider()

        st.subheader("Regional Profitability")

        region_summary = (
            filtered_df.groupby("Region")
            [["Sales", "Profit"]]
            .sum()
            .reset_index()
            .sort_values("Profit")
        )


        fig = px.bar(
            region_summary,
            x="Region",
            y="Profit",
            color="Profit",
            color_continuous_scale="RdYlGn",
            title="Profit by Region"
        )


        st.plotly_chart(
            fig,
            width="stretch"
        )


    # Discount analysis
    if "Discount" in filtered_df.columns:

        st.divider()

        st.subheader("Discount vs Profit Analysis")

        discount_df = (
            filtered_df.groupby("Discount")
            .agg(
                Sales=("Sales", "sum"),
                Profit=("Profit", "sum"),
                Transactions=("Profit", "count")
            )
            .reset_index()
        )


        fig = px.scatter(
            discount_df,
            x="Discount",
            y="Profit",
            size="Transactions",
            color="Profit",
            hover_data=["Sales", "Transactions"],
            title="How Discounts Affect Profitability",
            color_continuous_scale="RdYlGn"
        )


        st.plotly_chart(
            fig,
            width="stretch"
        )


# ==========================================
# TAB 3: MACHINE LEARNING RISK PREDICTION
# ==========================================

with tabs[2]:

    st.header("Transaction profit risk", icon=":material/query_stats:")

    st.caption(
        "Estimate the likelihood that a transaction will make a loss. "
        "Date-based model features are derived automatically."
    )


    if is_uploaded_dataset:
        try:
            custom_risk = train_uploaded_risk_model(
                df,
                dataset_signature
            )
        except ValueError as error:
            st.warning(
                "A custom risk model could not be trained from this upload.",
                icon=":material/info:"
            )
            st.write(str(error))
            st.caption(
                "Risk labels are derived from Profit (< $0 is a loss). "
                "Map the available prediction fields and upload enough "
                "examples of both outcomes."
            )
        else:
            st.caption(
                "A Logistic Regression model was trained from the uploaded "
                "dataset. Loss labels are derived from Profit < $0."
            )
            validation_col1, validation_col2, validation_col3 = st.columns(3)
            validation_col1.metric(
                "Validation ROC-AUC",
                f"{custom_risk['roc_auc']:.2f}"
            )
            validation_col2.metric(
                "Validation accuracy",
                f"{custom_risk['accuracy']:.1%}"
            )
            validation_col3.metric(
                "Validation rows",
                f"{custom_risk['validation_rows']:,}"
            )
            st.caption(
                f"Validation used a {custom_risk['split_method']} split "
                f"({custom_risk['training_rows']:,} training rows). "
                "These scores estimate performance on held-out rows and "
                "are not a guarantee of future results."
            )

            model_features = custom_risk["feature_columns"]
            date_features = {
                "Order_Month",
                "Order_DayOfWeek"
            }.intersection(model_features)
            custom_input = {}

            with st.form(f"custom_prediction_form_{dataset_signature}"):
                st.subheader("Enter a transaction to assess")
                input_columns = st.columns(2)

                if date_features:
                    date_default = (
                        df["Order.Date"].dropna().max().date()
                        if "Order.Date" in df.columns
                        and df["Order.Date"].notna().any()
                        else pd.Timestamp.today().date()
                    )
                    custom_order_date = st.date_input(
                        "Order date",
                        value=date_default,
                        key=f"custom_prediction_date_{dataset_signature}"
                    )
                else:
                    custom_order_date = None

                for feature_index, feature in enumerate(model_features):
                    if feature in date_features:
                        continue

                    with input_columns[feature_index % 2]:
                        series = df[feature]
                        if pd.api.types.is_numeric_dtype(series):
                            default_value = float(series.median())
                            if pd.api.types.is_integer_dtype(series.dtype):
                                custom_input[feature] = st.number_input(
                                    feature,
                                    value=int(round(default_value)),
                                    step=1,
                                    key=(
                                        f"custom_prediction_{dataset_signature}_"
                                        f"{feature}"
                                    )
                                )
                            else:
                                custom_input[feature] = st.number_input(
                                    feature,
                                    value=default_value,
                                    key=(
                                        f"custom_prediction_{dataset_signature}_"
                                        f"{feature}"
                                    )
                                )
                        else:
                            values = series.dropna().astype(str)
                            unique_values = sorted(values.unique().tolist())
                            if len(unique_values) <= 100:
                                custom_input[feature] = st.selectbox(
                                    feature,
                                    options=unique_values,
                                    index=(
                                        unique_values.index(
                                            values.mode().iloc[0]
                                        )
                                        if not values.empty
                                        and values.mode().iloc[0] in unique_values
                                        else 0
                                    ),
                                    key=(
                                        f"custom_prediction_{dataset_signature}_"
                                        f"{feature}"
                                    )
                                )
                            else:
                                common_value = (
                                    values.mode().iloc[0]
                                    if not values.empty
                                    else ""
                                )
                                custom_input[feature] = st.text_input(
                                    feature,
                                    value=common_value,
                                    help=(
                                        "Type a category value. Values not "
                                        "seen during training are treated as "
                                        "unknown by the model."
                                    ),
                                    key=(
                                        f"custom_prediction_{dataset_signature}_"
                                        f"{feature}"
                                    )
                                )

                analyze_custom_button = st.form_submit_button(
                    "Analyze transaction risk",
                    icon=":material/search:",
                    width="stretch"
                )

            if analyze_custom_button:
                try:
                    if "Order_Month" in date_features:
                        custom_input["Order_Month"] = custom_order_date.month
                    if "Order_DayOfWeek" in date_features:
                        custom_input["Order_DayOfWeek"] = custom_order_date.weekday()

                    input_data = pd.DataFrame(
                        [custom_input],
                        columns=model_features
                    )
                    prediction = custom_risk["model"].predict(input_data)[0]
                    probabilities = custom_risk["model"].predict_proba(
                        input_data
                    )[0]
                    loss_index = list(
                        custom_risk["model"].classes_
                    ).index(1)
                    loss_probability = probabilities[loss_index]

                    st.subheader(
                        "Prediction results",
                        icon=":material/assessment:"
                    )
                    result_col1, result_col2 = st.columns(2)
                    result_col1.metric(
                        "Estimated loss probability",
                        f"{loss_probability:.2%}"
                    )
                    if prediction == 1:
                        result_col2.error("⚠️ Predicted loss")
                    else:
                        result_col2.success("✅ Predicted profitable")

                    if loss_probability >= 0.70:
                        st.error(
                            "HIGH RISK: The model estimates a high "
                            "probability of financial loss."
                        )
                    elif loss_probability >= 0.40:
                        st.warning(
                            "MODERATE RISK: Review the transaction "
                            "pricing and operating assumptions."
                        )
                    else:
                        st.success(
                            "LOW RISK: The model estimates a relatively "
                            "low probability of financial loss."
                        )

                    classifier = custom_risk["model"].named_steps[
                        "classifier"
                    ]
                    preprocessor = custom_risk["model"].named_steps[
                        "preprocessor"
                    ]
                    transformed_input = preprocessor.transform(input_data)
                    if hasattr(transformed_input, "toarray"):
                        transformed_values = transformed_input.toarray()[0]
                    else:
                        transformed_values = transformed_input[0]

                    feature_contributions = pd.DataFrame({
                        "Model factor": preprocessor.get_feature_names_out(),
                        "Contribution toward loss": (
                            transformed_values * classifier.coef_[0]
                        )
                    })
                    feature_contributions = (
                        feature_contributions[
                            feature_contributions[
                                "Contribution toward loss"
                            ].abs() > 1e-8
                        ]
                        .assign(
                            Magnitude=lambda values: values[
                                "Contribution toward loss"
                            ].abs()
                        )
                        .nlargest(6, "Magnitude")
                        .drop(columns="Magnitude")
                        .sort_values(
                            "Contribution toward loss",
                            ascending=False
                        )
                    )
                    if not feature_contributions.empty:
                        st.markdown("**What influenced this estimate**")
                        st.dataframe(
                            feature_contributions,
                            width="stretch",
                            hide_index=True,
                            column_config={
                                "Contribution toward loss": (
                                    st.column_config.NumberColumn(
                                        format="%.3f"
                                    )
                                )
                            }
                        )

                    st.caption(
                        "This estimate reflects patterns in the uploaded "
                        "historical data. Positive contributions push the "
                        "model toward predicting a loss; negative values push "
                        "it away. These are model associations, not causes, "
                        "and do not guarantee the transaction's outcome."
                    )
                except (ValueError, TypeError) as error:
                    st.error(f"Could not score this transaction: {error}")

    elif model is None:

        st.error(
            "Trained model not found. "
            "Run train_model.py first."
        )


    else:

        with st.form("prediction_form"):

            col1, col2, col3 = st.columns(3)


            with col1:

                st.markdown("**Product and pricing**")

                category = st.selectbox(
                    "Category",
                    df["Category"].dropna().unique()
                )

                sub_category = st.selectbox(
                    "Sub-Category",
                    df["Sub.Category"].dropna().unique()
                )

                sales = st.number_input(
                    "Sales ($)",
                    min_value=1.0,
                    value=250.0
                )


            with col2:

                st.markdown("**Order and fulfillment**")

                discount = st.slider(
                    "Discount",
                    0.0,
                    0.8,
                    0.2
                )

                quantity = st.number_input(
                    "Quantity",
                    min_value=1,
                    value=3
                )

                ship_mode = st.selectbox(
                    "Shipping Mode",
                    df["Ship.Mode"].dropna().unique()
                )


            with col3:

                st.markdown("**Market and customer**")

                market = st.selectbox(
                    "Market",
                    df["Market"].dropna().unique()
                )

                segment = st.selectbox(
                    "Segment",
                    df["Segment"].dropna().unique()
                )

                priority = st.selectbox(
                    "Order Priority",
                    df["Order.Priority"].dropna().unique()
                )


            predict_button = st.form_submit_button(
                "Analyze transaction risk",
                icon=":material/search:",
                width="stretch"
            )


        if predict_button:

            try:

                # Build a baseline from actual dataset values.
                # This avoids inventing fixed city, year and region values.

                input_row = df.iloc[[0]].copy()


                # Replace relevant fields with user inputs.
                user_inputs = {
                    "Category": category,
                    "Sub.Category": sub_category,
                    "Sales": sales,
                    "Discount": discount,
                    "Quantity": quantity,
                    "Ship.Mode": ship_mode,
                    "Market": market,
                    "Segment": segment,
                    "Order.Priority": priority
                }


                for column, value in user_inputs.items():

                    if column in input_row.columns:

                        input_row.loc[
                            input_row.index[0],
                            column
                        ] = value


                if "Order.Date" not in input_row.columns:
                    raise ValueError(
                        "The dataset must include Order.Date to create "
                        "the model's date features."
                    )

                order_dates = pd.to_datetime(
                    input_row["Order.Date"],
                    errors="coerce"
                )

                if order_dates.isna().any():
                    raise ValueError(
                        "A valid Order.Date is required to create "
                        "the model's date features."
                    )

                input_row["Order_Month"] = order_dates.dt.month
                input_row["Order_DayOfWeek"] = order_dates.dt.day_of_week


                # Use the model's original feature names when available.
                model_features = getattr(
                    model,
                    "feature_names_in_",
                    None
                )


                if model_features is not None:

                    missing_features = [
                        feature for feature in model_features
                        if feature not in input_row.columns
                    ]


                    if missing_features:

                        raise ValueError(
                            f"Missing model features: {missing_features}"
                        )


                    input_data = input_row[
                        list(model_features)
                    ]


                else:

                    input_data = input_row


                prediction = model.predict(input_data)[0]


                probabilities = model.predict_proba(
                    input_data
                )[0]


                classes = list(model.classes_)


                if 1 not in classes:

                    raise ValueError(
                        "The model does not contain loss class 1."
                    )


                loss_index = classes.index(1)

                loss_probability = probabilities[loss_index]


                risk_band = (
                    "High" if loss_probability >= 0.70
                    else "Moderate" if loss_probability >= 0.40
                    else "Low"
                )
                observed_loss_rate = float(
                    (df["Profit"] < 0).mean()
                )

                with st.container(border=True):
                    st.subheader(
                        "Prediction results",
                        icon=":material/assessment:"
                    )

                    result_columns = st.columns(4)
                    result_columns[0].metric(
                        "Estimated loss probability",
                        f"{loss_probability:.2%}"
                    )
                    result_columns[1].metric(
                        "Estimated profitable probability",
                        f"{1 - loss_probability:.2%}"
                    )
                    result_columns[2].metric(
                        "Model classification",
                        "Predicted loss"
                        if prediction == 1
                        else "Predicted profitable"
                    )
                    result_columns[3].metric(
                        "Historical loss rate",
                        f"{observed_loss_rate:.2%}"
                    )

                    st.progress(
                        float(min(max(loss_probability, 0), 1)),
                        text=(
                            f"{risk_band} review band — "
                            f"{loss_probability:.1%} estimated loss score"
                        )
                    )

                    if risk_band == "High":
                        st.error(
                            "High risk: review the transaction’s price, "
                            "discount, quantity, and other listed inputs "
                            "before approving it."
                        )
                    elif risk_band == "Moderate":
                        st.warning(
                            "Moderate risk: check the strongest factors "
                            "below and compare the transaction with similar "
                            "historical records."
                        )
                    else:
                        st.success(
                            "Low risk: the model sees a relatively low "
                            "loss score for this transaction. Continue "
                            "with normal margin and pricing checks."
                        )

                    st.caption(
                        "The risk band is a review guide: low is below 40%, "
                        "moderate is 40–69%, and high is 70% or above. "
                        "The model classification uses the classifier’s "
                        "own decision threshold, so it can differ from the "
                        "review band. Historical loss rate describes the "
                        "training data; it is context, not a direct "
                        "one-to-one comparison."
                    )

                contribution_table = get_model_contributions(
                    model,
                    input_data
                )
                if not contribution_table.empty:
                    st.subheader(
                        "What influenced this estimate",
                        icon=":material/insights:"
                    )
                    st.caption(
                        "These are the model’s strongest input contributions, "
                        "not causal explanations. Positive values push the "
                        "score toward loss; negative values push it away."
                    )
                    contribution_chart = px.bar(
                        contribution_table,
                        x="Contribution toward loss",
                        y="Model factor",
                        orientation="h",
                        color="Contribution toward loss",
                        color_continuous_scale=[
                            "#2E8B57",
                            "#9AA0A6",
                            "#D9534F"
                        ],
                        color_continuous_midpoint=0,
                        hover_data={
                            "Contribution toward loss": ":.3f"
                        },
                        labels={
                            "Contribution toward loss":
                                "Contribution (log-odds)",
                            "Model factor": "Input"
                        }
                    )
                    contribution_chart.add_vline(
                        x=0,
                        line_dash="dash",
                        line_color="gray"
                    )
                    contribution_chart.update_layout(
                        height=max(280, 48 * len(contribution_table)),
                        showlegend=False,
                        coloraxis_showscale=False,
                        margin=dict(l=20, r=20, t=20, b=20)
                    )
                    st.plotly_chart(
                        contribution_chart,
                        width="stretch"
                    )

                input_snapshot = pd.DataFrame({
                    "Model input": input_data.columns,
                    "Value used": [
                        str(input_data.iloc[0][column])
                        for column in input_data.columns
                    ],
                    "Source": [
                        "Entered in this form"
                        if column in user_inputs
                        else "Derived from first-row Order.Date"
                        if column in {"Order_Month", "Order_DayOfWeek"}
                        else "First dataset row (baseline)"
                        for column in input_data.columns
                    ]
                })
                with st.expander("Review all model inputs"):
                    st.caption(
                        "The form does not ask for every field used by the "
                        "trained model. Unentered fields currently use the "
                        "first dataset row as a baseline."
                    )
                    st.dataframe(
                        input_snapshot,
                        width="stretch",
                        hide_index=True
                    )

                st.caption(
                    "This estimate reflects patterns learned from historical "
                    "data. It is not a guarantee of actual profitability."
                )


            except Exception as e:

                st.error(f"Prediction failed: {e}")



# ==========================================
# TAB 4: GEMINI AI BUSINESS ANALYST
# ==========================================

with tabs[3]:

    st.header("💡 AI Business Analyst")

    st.markdown(
        "Generate an executive business report using "
        "Gemini AI and actual dataset statistics."
    )

    st.info(
        "The AI analyst evaluates profitability, "
        "loss patterns, discounts and business segments."
    )

    # Keep the report available across Streamlit reruns.
    if "ai_business_report" not in st.session_state:
        st.session_state.ai_business_report = None

    # Generate report button
    if st.button(
        "🚀 Generate AI Executive Report",
        width="stretch",
        key="generate_ai_report"
    ):

        with st.spinner(
            "Gemini is investigating business performance..."
        ):

            try:

                # ----------------------------------
                # 1. SUB-CATEGORY ANALYSIS
                # ----------------------------------

                if "Sub.Category" in filtered_df.columns:

                    analysis_df = filtered_df.copy()

                    analysis_df["Is_Loss"] = (
                        analysis_df["Profit"] < 0
                    )

                    category_report = (
                        analysis_df.groupby("Sub.Category")
                        .agg(
                            Sales=("Sales", "sum"),
                            Profit=("Profit", "sum"),
                            Records=("Profit", "count"),
                            Loss_Records=("Is_Loss", "sum")
                        )
                        .reset_index()
                    )

                    category_report["Loss_Rate"] = (
                        category_report["Loss_Records"]
                        / category_report["Records"]
                        * 100
                    )

                    category_report = category_report.sort_values(
                        "Profit",
                        ascending=True
                    )

                    weakest_categories = (
                        category_report.head(5)
                        .round(2)
                        .to_string(index=False)
                    )

                    strongest_categories = (
                        category_report.tail(5)
                        .sort_values("Profit", ascending=False)
                        .round(2)
                        .to_string(index=False)
                    )

                else:

                    weakest_categories = "Not available"
                    strongest_categories = "Not available"


                # ----------------------------------
                # 2. REGIONAL ANALYSIS
                # ----------------------------------

                if "Region" in filtered_df.columns:

                    regional_report = (
                        filtered_df.groupby("Region")
                        [["Sales", "Profit"]]
                        .sum()
                        .sort_values("Profit")
                        .round(2)
                        .to_string()
                    )

                else:

                    regional_report = "Not available"


                # ----------------------------------
                # 3. DISCOUNT ANALYSIS
                # ----------------------------------

                if "Discount" in filtered_df.columns:

                    discount_report = (
                        filtered_df.groupby("Discount")
                        .agg(
                            Sales=("Sales", "sum"),
                            Profit=("Profit", "sum"),
                            Records=("Profit", "count")
                        )
                        .reset_index()
                        .sort_values("Profit")
                        .round(2)
                        .to_string(index=False)
                    )

                else:

                    discount_report = "Not available"


                # ----------------------------------
                # 4. FINANCIAL METRICS
                # ----------------------------------

                metrics_summary = f"""
PROFITLEAK AI - BUSINESS INVESTIGATION REPORT

FINANCIAL PERFORMANCE

Total Sales: ${total_sales:,.2f}
Net Profit: ${net_profit:,.2f}
Profit Margin: {profit_margin:.2f}%

Unique Orders: {unique_orders:,}
Order-Line Records: {total_records:,}

Loss-Making Records: {loss_records:,}
Profitable Records: {profitable_records:,}
Break-Even Records: {break_even_records:,}

Loss Rate: {loss_rate:.2f}%
Total Loss Amount: ${total_loss:,.2f}

Average Order Value: ${average_order_sales:,.2f}
Average Profit per Record: ${average_profit_per_record:,.2f}


WEAKEST SUB-CATEGORIES:

{weakest_categories}


STRONGEST SUB-CATEGORIES:

{strongest_categories}


REGIONAL PERFORMANCE:

{regional_report}


DISCOUNT PERFORMANCE:

{discount_report}


ANALYSIS INSTRUCTIONS:

1. Identify the biggest profit leakage areas.
2. Explain the weakest business segments.
3. Investigate possible discount-related risks.
4. Identify opportunities to improve profitability.
5. Provide five practical business recommendations.
6. Separate actual findings from possible explanations.
7. Do not invent facts or claim causation from correlations.
8. Write a concise executive report.
"""


                # ----------------------------------
                # 5. GEMINI API REQUEST
                # ----------------------------------

                insight = get_gemini_business_insights(
                    metrics_summary
                )

                if not insight:

                    st.session_state.ai_business_report = {
                        "status": "error",
                        "content": "Gemini returned an empty response."
                    }

                elif insight.startswith("ERROR:"):

                    st.session_state.ai_business_report = {
                        "status": "error",
                        "content": insight
                    }

                else:

                    st.session_state.ai_business_report = {
                        "status": "success",
                        "content": insight
                    }


            except Exception as e:

                st.session_state.ai_business_report = {
                    "status": "error",
                    "content": str(e)
                }


    # ----------------------------------
    # 6. DISPLAY GENERATED REPORT
    # ----------------------------------

    report = st.session_state.ai_business_report

    if report:

        st.divider()

        if report["status"] == "success":

            st.success("Business analysis completed.")

            st.subheader("📊 Executive Business Report")

            st.markdown(report["content"])

            st.download_button(
                "📥 Download AI Business Report",
                data=report["content"],
                file_name="ProfitLeak_AI_Executive_Report.txt",
                mime="text/plain",
                width="stretch"
            )

        else:

            error_content = report["content"]
            if "temporarily unavailable" in error_content.lower():
                st.error("Gemini is temporarily unavailable")
                st.warning(error_content)
                st.caption(
                    "This is a temporary Gemini service-capacity issue, "
                    "not an indication that your API key is invalid. "
                    "Please try generating the report again shortly."
                )
            else:
                st.error("AI Business Analysis Failed")
                st.warning(error_content)

            if (
                "temporarily unavailable" not in error_content.lower()
                and "timed out" in error_content.lower()
            ):
                st.caption(
                    "The request exceeded the response time limit. "
                    "Your API key was accepted, but Gemini did not "
                    "finish the report in time."
                )
            elif "temporarily unavailable" not in error_content.lower():
                st.caption(
                    "Check your Gemini API key, internet connection, "
                    "model availability and terminal errors."
                )


# ==========================================
# TAB 5: DATA EXPLORER
# ==========================================

with tabs[4]:

    st.header("📁 Dataset Explorer")

    st.caption(f"Active data source: {dataset_label}")

    if is_uploaded_dataset:
        st.subheader("Uploaded source preview")
        st.dataframe(
            uploaded_source_df.head(50),
            width="stretch",
            hide_index=True
        )

        st.subheader("Column mapping and validation")
        st.dataframe(
            mapping_report,
            width="stretch",
            hide_index=True
        )


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Total Rows",
        f"{len(filtered_df):,}"
    )


    col2.metric(
        "Total Columns",
        f"{len(filtered_df.columns):,}"
    )


    col3.metric(
        "Missing Values",
        f"{filtered_df.isnull().sum().sum():,}"
    )


    st.subheader("Filtered Dataset")


    st.dataframe(
        filtered_df,
        width="stretch",
        height=450
    )


    st.download_button(
        "📥 Download Filtered Dataset",
        data=filtered_df.to_csv(index=False),
        file_name="profitleak_filtered_data.csv",
        mime="text/csv"
    )


    st.divider()

    st.subheader("Column Information")


    column_info = pd.DataFrame({
        "Column": filtered_df.columns,

        "Data Type": filtered_df.dtypes.astype(str).values,

        "Unique Values": [
            filtered_df[col].nunique()
            for col in filtered_df.columns
        ],

        "Missing Values": [
            filtered_df[col].isnull().sum()
            for col in filtered_df.columns
        ]
    })


    st.dataframe(
        column_info,
        width="stretch",
        hide_index=True
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ProfitLeak AI | Business Intelligence Investigator | "
    "Powered by Python, Streamlit, Machine Learning & Gemini AI"
)
