import asyncio
import unittest

from api import analyze_rows, app, predict_risk, process_rows


class ProcessingApiTests(unittest.TestCase):
    def test_startup_logs_mounted_api_endpoints(self):
        async def run_lifespan():
            async with app.router.lifespan_context(app):
                pass

        with self.assertLogs("uvicorn.error", level="INFO") as logs:
            asyncio.run(run_lifespan())

        for endpoint in (
            "Mounted GET /health",
            "Mounted POST /v1/process",
            "Mounted POST /v1/analyze",
            "Mounted POST /v1/predict",
        ):
            self.assertTrue(any(message.endswith(endpoint) for message in logs.output))

    def test_process_rows_suggests_headers_and_returns_canonical_rows(self):
        result = process_rows([
            {
                "Net Sales": "$125.50",
                "Net Profit": "-12.25",
                "Qty": "3",
                "Region": "West",
            }
        ])

        self.assertEqual(result["mapping"]["sales"], "Net Sales")
        self.assertEqual(result["rows"][0]["Sales"], 125.5)
        self.assertEqual(result["rows"][0]["Profit"], -12.25)
        self.assertEqual(result["rows"][0]["Region"], "West")

    def test_process_rows_rejects_missing_required_mapping(self):
        with self.assertRaisesRegex(ValueError, "Map the required column"):
            process_rows([{"Revenue": 100, "Status": "paid"}])

    def test_analyze_rows_calculates_profit_and_regional_loss_rate(self):
        analytics = analyze_rows([
            {"Sales": 100, "Profit": -20, "Discount": 10, "Region": "West", "Product": "A"},
            {"Sales": 200, "Profit": 50, "Discount": 20, "Region": "West", "Product": "B"},
            {"Sales": 50, "Profit": -5, "Discount": 5, "Region": "East", "Product": "A"},
        ])

        self.assertEqual(analytics["summary"]["totalSales"], 350)
        self.assertEqual(analytics["summary"]["totalProfit"], 25)
        self.assertEqual(analytics["summary"]["lossMakingTransactions"], 2)
        self.assertEqual(analytics["regionalPerformance"][0]["lossRate"], 50)

    def test_predict_risk_returns_model_probability_and_validation(self):
        rows = [
            {
                "Sales": 100 + index * 10,
                "Profit": -20 if index % 3 == 0 else 15,
                "Discount": 40 if index % 3 == 0 else 5,
                "Quantity": index % 7 + 1,
                "Region": "South" if index % 2 else "North",
                "Category": "Furniture" if index % 4 else "Electronics",
                "Sub-Category": "Office" if index % 4 else "Lighting",
                "Segment": "SMB" if index % 2 else "Retail",
            }
            for index in range(60)
        ]

        prediction = predict_risk(
            rows,
            {"sales": "400", "discount": "30", "quantity": "4", "region": "South"},
        )

        self.assertGreaterEqual(prediction["probability"], 0)
        self.assertLessEqual(prediction["probability"], 100)
        self.assertIn(prediction["classification"], {"Low Risk", "Medium Risk", "High Risk"})
        self.assertGreater(prediction["validation"]["trainingRows"], 0)


if __name__ == "__main__":
    unittest.main()
