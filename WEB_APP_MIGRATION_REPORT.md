# ProfitLeak AI Web App Migration Report

**Purpose:** Product and engineering handoff for rebuilding ProfitLeak AI as a browser-based MERN application while preserving the existing analytics, upload workflow, machine-learning predictions, and Gemini reporting.

**Current baseline:** The project is a Python/Streamlit application in `app.py`. It reads a bundled retail CSV, supports uploaded CSV and Excel workbooks with editable field mapping, provides dashboard and leakage analysis, trains Logistic Regression models for eligible uploaded datasets, and generates Gemini reports from calculated metrics. The trained bundled model is a scikit-learn pipeline saved as `trained_model.pkl`.

## 1. Executive summary

Build a React web application backed by an Express API and MongoDB. Retain a small Python FastAPI service for scikit-learn training, inference, and the existing Python Gemini integration. The browser should never load a pickle model or receive a Gemini API key.

The migration should be incremental. First establish dataset upload, column mapping, shared filters, and dashboard analytics. Then add leakage analysis, risk prediction, AI reports, and downloadable reports. Keep the current Streamlit application available until the web version meets its acceptance criteria.

## 2. Product goals

- Let a business user upload a sales dataset and understand whether it is usable.
- Translate diverse source headers into a consistent internal schema through suggestions and explicit user mapping.
- Explore sales, profit, loss rates, products, locations, discounts, and trends using shared filters.
- Estimate loss risk for an individual proposed transaction with understandable model context.
- Generate concise, data-grounded business reports without exposing credentials or sending raw customer records to Gemini.
- Support persistent datasets and reports for authenticated users when the product is deployed for multiple users.

## 3. Current capabilities and migration status

| Capability | Current Streamlit behavior | Web migration requirement |
|---|---|---|
| Executive dashboard | Sales, profit, margin, loss metrics, monthly trends, category and product views; date and business filters | Recreate as responsive React dashboard. Filters must apply consistently to all panels and be shareable within a dataset session. |
| Upload and mapping | CSV, `.xlsx`, `.xls`; Excel worksheet selection; suggested and editable mappings; source preview; required Sales and Profit validation | Make upload a staged workflow with persistent job state, mapping review, row/type validation, and clear recovery from errors. |
| Custom filters | Mapped dimensions and selectable unmapped source columns, including numeric ranges | Preserve custom fields as filterable dimensions where their cardinality is appropriate. |
| Leakage analysis | Sub-category, region, discount, product-level investigations | Add product and geographic drill-downs to state/city where mapped; show sample sizes and loss amounts/rates. |
| Risk prediction | Bundled trained model and a separately trained Logistic Regression model for eligible uploaded data | Keep training/inference in Python. Show held-out validation metrics, prediction score, risk band, influential inputs, and the values actually used. |
| AI analyst | Gemini receives calculated summaries and returns an executive report; primary/fallback model handling exists | Call the model server-side. Add Q&A only when answers can be grounded in calculated, filtered dataset results. |
| Downloads | CSV reports and text report | Add filtered CSV first; PDF and Excel exports are a later phase. |

## 4. Recommended architecture

```text
React + TypeScript browser app
        |
        | HTTPS / JSON, multipart upload
        v
Express + Node.js API
  - Authentication and authorization
  - Dataset lifecycle and API validation
  - Upload orchestration and report metadata
  - Rate limits and audit events
        |                  \
        |                   \---- MongoDB
        |                         users, datasets, mappings,
        |                         jobs, report metadata
        v
Python FastAPI service
  - CSV/Excel validation and canonicalization
  - Dashboard and leakage aggregation
  - Scikit-learn train/evaluate/predict
  - Gemini report generation
        |
        +---- Private object storage for original files and
              larger normalized datasets/model artifacts
```

### Why Python remains

`trained_model.pkl` contains scikit-learn objects and cannot be loaded by Node.js. Rewriting the preprocessing and model inference in JavaScript risks mismatching feature engineering, category handling, and probability output. Use FastAPI as a private service behind Express. The React browser calls Express only; Express authorizes and forwards supported work to FastAPI.

MongoDB should hold ownership, mappings, statuses, configuration, and small metadata—not necessarily every row in a large upload. Keep original files and large normalized datasets in private object storage or a controlled data store, referenced by dataset ID. Select the storage strategy based on expected dataset sizes and retention requirements.

## 5. Main user journey

1. **Sign in and create a workspace** (authentication can be omitted from a single-user local prototype, but is required before multi-user deployment).
2. **Upload a dataset:** accept CSV and Excel; for workbooks, select a worksheet. Show filename, size, row/column counts, and a sample preview.
3. **Map columns:** propose matches for Sales and Profit and optional date, order, product, category, geography, discount, quantity, segment, market, and shipping fields. Let users change every mapping.
4. **Validate and confirm:** report invalid numeric/date values, missing required values, duplicate headers, and excluded rows. Do not silently interpret an unmapped field as a required one.
5. **Analyze:** open the dashboard only after required mappings pass. Keep the active dataset and global filters visible.
6. **Investigate leakage:** drill from overall losses into product, category, region, state, city, and discount views where those dimensions exist.
7. **Predict risk:** train a dataset-specific model only when the target and feature data pass eligibility checks; show validation results before accepting predictions.
8. **Generate an AI report:** provide the current filter scope, exact calculated metrics, generation status, and a retry path.
9. **Export:** download filtered data and reports in supported formats.

## 6. Functional requirements

### Dataset upload and mapping

- Accept `.csv`, `.xlsx`, and `.xls`; reject unsupported, empty, corrupt, or oversized uploads with an actionable message.
- For Excel, expose worksheet selection and validate the selected worksheet.
- Preview the original column names and representative values before mapping.
- Suggest mappings from normalized names and aliases. Suggestions are conveniences, not guarantees; users must be able to override them.
- Require numeric Sales and Profit columns to calculate profitability and derive the loss target. If Profit is not available, explain that loss/leakage and supervised risk prediction cannot be calculated from this dataset.
- Validate mapped numeric and date values. Show invalid counts and examples. Allow the user to correct the mapping or cancel; do not silently coerce invalid non-empty values into valid records.
- Show how many rows are retained/excluded and why. Preserve an audit summary of the mapping and validation.
- Normalize a copy of the input to canonical internal field names; retain the source file unchanged.

### Executive dashboard and leakage analysis

- Provide total sales, net profit, profit margin, loss amount, loss-line rate, profitable lines, and order count when order identifiers exist.
- Define metric denominators in the UI: the current app's loss rate is based on order-line rows, not unique orders.
- Support date range and mapped category, region, segment, and market filters. Provide optional user-selected filters from unmapped fields with manageable cardinality.
- Use the exact same filter state for KPI cards, trends, product lists, leakage views, and exports.
- Include top and lowest-net-profit products, sub-category profitability, geography, and discount analysis. Label any correlation as descriptive, not causal.
- Display empty states and sample sizes; never show stale results as if a filter succeeded.

### Transaction risk prediction

- Keep the bundled model separate from models trained for user-uploaded data.
- For uploaded data, create the target from `Profit < 0`; require both outcome classes and sufficient examples, and report when this is not met.
- Use a held-out evaluation split. When order IDs exist, keep all rows from an order in one split to reduce order leakage.
- Return loss probability, the classifier's prediction, review risk band, validation metrics, and an explanation of the strongest model contributions.
- Exclude target/leakage fields from training features. Do not train on Profit, post-outcome fields, or identifiers that leak the answer.
- Require users to provide the fields used for prediction or clearly show documented defaults. Do not silently fill important features from an unrelated first row.
- Explain that contributions show model association, not causation, and that predictions are estimates.

### AI Business Analyst

- Generate reports from backend-calculated metrics and ranked aggregates, not raw transaction/customer rows.
- Include the dataset ID, filter scope, and generation timestamp with each report.
- State that recommendations are model-generated interpretations and distinguish observed metrics from possible explanations.
- Use server-side secrets, bounded timeouts, limited retry/fallback behavior, loading states, and a retry action.
- If Gemini is unavailable, preserve the calculated dashboard and show a useful temporary-service message.
- Add interactive questions only after implementing a query layer that retrieves relevant, filtered, aggregated facts for each question.

## 7. Suggested API contract

All routes should be versioned (for example `/api/v1`). Every dataset route must verify the caller owns or can access that dataset.

| Method and route | Purpose |
|---|---|
| `POST /api/v1/datasets` | Upload a file; create a dataset and validation job; return dataset ID and status. |
| `GET /api/v1/datasets/:id` | Read upload, mapping, validation, and processing status. |
| `GET /api/v1/datasets/:id/preview` | Return source headers, detected types, sample rows, and mapping suggestions. |
| `PUT /api/v1/datasets/:id/mapping` | Save mapping; validate and canonicalize the dataset. |
| `GET /api/v1/datasets/:id/dashboard` | Return filtered KPI and time-series aggregates. |
| `GET /api/v1/datasets/:id/leakage` | Return product, category, geography, and discount aggregates. |
| `GET /api/v1/datasets/:id/filters` | Return available filter dimensions and bounded values/ranges. |
| `POST /api/v1/datasets/:id/risk-model` | Train and validate an eligible dataset-specific model. |
| `POST /api/v1/datasets/:id/predictions` | Score a transaction and return probability, band, and explanation. |
| `POST /api/v1/datasets/:id/ai-reports` | Generate a report from server-calculated filtered metrics. |
| `GET /api/v1/datasets/:id/reports/:reportId` | Read report status and result. |
| `GET /api/v1/datasets/:id/exports` | Create/download a scoped CSV, Excel, or PDF export. |

Long-running upload processing, model training, Gemini generation, and exports should return a job/report ID and status rather than hold an HTTP request open. The client can poll or subscribe to status updates.

### Example dashboard response

```json
{
  "datasetId": "dataset-id",
  "filterScope": {
    "dateFrom": "2024-01-01",
    "dateTo": "2024-03-31",
    "region": ["West"]
  },
  "metrics": {
    "sales": 125000.0,
    "netProfit": 18250.0,
    "profitMargin": 14.6,
    "lossAmount": 6700.0,
    "lossLineRate": 0.18,
    "orderCount": 412
  },
  "currency": "USD",
  "dataQuality": {
    "inputRows": 1000,
    "analyzedRows": 987,
    "excludedRows": 13
  }
}
```

## 8. Data model outline

- **User:** identity provider ID, email, display name, timestamps.
- **Workspace:** owner/member references, name, timestamps.
- **Dataset:** workspace/owner, original filename, storage reference, file format, selected worksheet, lifecycle status, source schema, canonical mapping, validation summary, row counts, currency/locale settings, creation/expiry timestamps.
- **Analysis job:** dataset, job type, state (`queued`, `running`, `succeeded`, `failed`), progress, safe error code/message, timestamps.
- **Risk model:** dataset, artifact reference, feature schema/version, training-data fingerprint, target definition, split method, evaluation metrics, library versions, creation/expiry.
- **AI report:** dataset, filter scope, calculated input summary, model name, report text, status, timestamps.
- **Audit event:** actor, workspace/dataset, action, safe metadata, timestamp. Do not log secrets or raw customer information.

## 9. Frontend structure

- `/login` — sign-in and workspace selection.
- `/datasets/new` — upload, worksheet choice, preview, mapping, validation.
- `/datasets/:datasetId/dashboard` — KPI cards, trends, shared filters, product ranking.
- `/datasets/:datasetId/leakage` — product/category/geography/discount analysis.
- `/datasets/:datasetId/risk` — model eligibility, validation, and prediction form/results.
- `/datasets/:datasetId/ai-analyst` — report history, generate/retry, future Q&A.
- `/datasets/:datasetId/data` — source/canonical previews, column profile, mapping review.
- Shared UI: dataset selector, filter bar, date range, data-quality notices, job status, export action.

Use typed API clients and shared response types. Keep filter state in the URL or a route-level state store so it can be refreshed and used consistently across pages.

## 10. Security, privacy, and reliability requirements

- Keep Gemini credentials, storage credentials, and database credentials server-side in deployment secrets.
- Enforce dataset ownership checks on every dataset/model/report route.
- Validate file extension, actual file type, size, row/column limits, and parser errors; use generated storage names rather than trusting user paths.
- Use HTTPS, restrictive CORS, request-size limits, rate limits, and authentication before multi-user use.
- Store uploads privately; define retention and deletion behavior. Delete source file, derived dataset, models, reports, and temporary artifacts together when requested.
- Do not send customer names, addresses, IDs, or full raw rows to Gemini. Send the smallest necessary aggregated context.
- Apply timeouts, bounded retries, cancellation where possible, and job status for long work. Errors must not expose stack traces, secrets, or internal storage paths.
- Pin and record Python/scikit-learn versions for serialized models; model artifacts should include their feature schema and training provenance.
- Make data processing idempotent so retries do not duplicate records or reports.

## 11. Phased implementation plan

### Phase 0 — Product and technical foundation

- Confirm target deployment, authentication needs, maximum upload size, retention, expected user/data volume, currency handling, and single-tenant vs multi-tenant operation.
- Create React/TypeScript, Express/TypeScript, FastAPI, and MongoDB project structure; define API schemas and local development setup.
- Define canonical dataset schema and shared metric definitions, including order-line vs order-level rates.

**Exit:** all services start locally; API health checks and typed client work; no production secrets are committed.

### Phase 1 — Upload, mapping, and executive dashboard

- Implement CSV/XLS/XLSX upload, worksheet selection, preview, mapping suggestions/editing, data validation, job status, and persistent dataset metadata.
- Implement shared date and dimension filters and the executive dashboard.
- Support unmapped custom filter dimensions with appropriate cardinality limits.

**Exit:** a user can upload at least two differently named but equivalent datasets, map them, see correct totals, filter them, and refresh the browser without losing the dataset session.

### Phase 2 — Profit leakage investigation

- Implement product/sub-category rankings, loss amount/rate, geographic rollups, and discount views.
- Connect all views and CSV exports to the shared filter scope.

**Exit:** aggregate totals reconcile to the mapped source data; filters and drill-downs behave consistently.

### Phase 3 — Risk model service and UI

- Implement FastAPI training, validation, model artifact lifecycle, scoring, and contribution explanations.
- Keep order groups isolated between training and validation when available.
- Present eligibility requirements and model quality before prediction.

**Exit:** tests prove no target leakage, group separation, correct probabilities, clear insufficient-data handling, and reproducible model metadata.

### Phase 4 — Gemini reports and grounded Q&A

- Move Gemini calls behind the service; use bounded latency/retries and report jobs/status.
- Generate reports from verified aggregates; add questions only with data retrieval and grounding.

**Exit:** prompt input is inspectable and contains aggregates rather than raw personal data; outage handling leaves other app features usable.

### Phase 5 — Excel/PDF reports and release hardening

- Add downloadable filtered Excel and PDF reports, AI recommendations, deployment monitoring, backups, and user acceptance testing.

**Exit:** exports reconcile with on-screen filters; deletion, permissions, backup/restore, and deployment runbooks are tested.

## 12. Acceptance criteria

1. A user can upload supported CSV and Excel files and select the intended workbook sheet.
2. Mapping suggestions are editable; required Sales/Profit mapping and data type validation produce actionable errors.
3. The app identifies excluded rows and preserves a validation summary.
4. Dashboard figures match independent calculations on the same canonical filtered rows.
5. Date and dimension filters have identical scope across dashboard, leakage analysis, and exports.
6. Unmapped low-cardinality dimensions can be enabled as filters without disrupting standard filters.
7. Risk training is unavailable when target classes or sample sizes are inadequate; otherwise, validation is held out and documented.
8. Predictions report model version, loss probability, risk band, influential inputs, and all values actually sent to the model.
9. Gemini is called only by a backend service, with bounded duration and aggregate-only inputs.
10. Users cannot read, train on, or export another workspace's data.
11. Dataset deletion removes associated stored files, derived data, models, and reports according to retention policy.
12. Streamlit can be retired only after web acceptance tests and user acceptance testing pass.

## 13. Key risks and decisions to confirm

| Risk or open question | Recommended decision |
|---|---|
| Arbitrary datasets use different meanings, currencies, and row granularity | Require mapping and ask for currency and record granularity when they cannot be inferred. |
| Profit column is necessary for loss labels | Make Profit required for this product's loss analysis and supervised risk training; explain the limitation if absent. |
| Model trained on one dataset may not generalize to another | Train and validate per uploaded dataset; never silently reuse the bundled model for unrelated data. |
| Long processing blocks normal web requests | Use background jobs for uploads, training, AI, and exports. |
| Persistent uploads create privacy and storage obligations | Confirm retention period, deletion semantics, hosting region, and access controls before production. |
| Gemini may be slow or unavailable | Keep analysis asynchronous, show progress/status, use bounded fallback, and preserve non-AI functionality. |
| Current Streamlit behavior includes baseline values for model fields | In the web version, require explicit input or disclose each documented default; avoid hidden first-row defaults. |
| MERN alone does not run the current model | Approve the Python FastAPI companion service as part of the production architecture. |

## 14. Suggested team responsibilities

- **Product owner:** scope decisions, metric definitions, user acceptance, retention and access policy.
- **Frontend engineer:** React screens, filters, charts, upload/mapping flow, prediction and report UX.
- **Backend engineer:** Express APIs, auth, permissions, persistence, upload orchestration, jobs, exports.
- **ML/backend engineer:** FastAPI, data validation, model training/evaluation/inference, contribution output.
- **QA:** test datasets, metric reconciliation, upload edge cases, permissions, job failures, and browser behavior.

## 15. Immediate next steps

1. Approve architecture: React + Express + MongoDB + Python FastAPI.
2. Confirm whether the first web release is single-user/local or multi-user/deployed.
3. Agree on file size, row count, retention, currency, and dataset deletion expectations.
4. Create service skeletons and define canonical mapping/API contracts.
5. Implement Phase 1 first, using the existing Streamlit app as the behavior reference and regression oracle.

**Recommendation:** do not attempt a literal 2,600-line Streamlit-to-React translation. Extract and test data/analytics contracts, then rebuild each user journey behind stable APIs.
