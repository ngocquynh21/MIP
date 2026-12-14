from pathlib import Path
import logging

import numpy as np
import pandas as pd

# 1. Set up logging
# when you run the script, you will see the log messages in the console like when it synthtics data
# you can see how many rows are generated and how many columns are generated,..
logging.basicConfig(level=logging.INFO, 
                    format = '%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# 2. Class for generating synthetic data
class SyntheticDataGenerator:
    def __init__(self, 
                 n_customers : int = 10_000, 
                 seed : int = 42):
        self.n_customers = n_customers
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        # Project root: MIP
        self.project_root = Path(__file__).resolve().parents[1]

        # Output directory: MIP/data/
        self.output_dir = self.project_root / "data"

        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Generator initialised.")
        logger.info("Project root: %s", self.project_root)
        logger.info("Output directory: %s", self.output_dir)
 # 3. Generate customer dataset
    def generate_customers(self) -> pd.DataFrame:

        logger.info("Generating customers dataset...")

        n = self.n_customers

        age = self.rng.integers(18, 81, size=n)

        income_band = self.rng.choice(
            ["Low", "Medium", "High"],
            size=n,
            p=[0.35, 0.45, 0.20],
        )
        customer_segment = self.rng.choice(
            ["Young Digital", "Mass Market", "Affluent"],
            size=n,
            p=[0.30, 0.50, 0.20],
        )

        tenure_months = self.rng.integers(1, 241, size=n)

        active_product_count = self.rng.integers(1, 6, size=n)

        avg_balance_3m = np.round(
            self.rng.lognormal(mean=8.5, sigma=1.0, size=n),
            2,
        )

        monthly_app_logins_3m = self.rng.poisson(
            lam=12,
            size=n,
        )

        monthly_transactions_3m = self.rng.poisson(
            lam=15,
            size=n,
        )

        credit_card_spend_3m = np.round(
            self.rng.gamma(shape=2.0, scale=300.0, size=n),
            2,
        )

        salary_account_flag = self.rng.choice(
            [True, False],
            size=n,
            p=[0.65, 0.35],
        )

        savings_account_flag = self.rng.choice(
            [True, False],
            size=n,
            p=[0.55, 0.45],
        )

        digital_engagement_score = np.clip(
            self.rng.normal(loc=50, scale=15, size=n),
            0,
            100,
        )

        recency_days = self.rng.integers(0, 91, size=n)

        transaction_trend_3m = np.round(
            self.rng.normal(loc=0, scale=0.20, size=n),
            3,
        )

        app_login_trend_3m = np.round(
            self.rng.normal(loc=0, scale=0.25, size=n),
            3,
        )

        voucher_redemption_rate_12m = np.round(
            self.rng.beta(a=2, b=8, size=n),
            3,
        )

        campaign_response_rate_12m = np.round(
            self.rng.beta(a=2, b=6, size=n),
            3,
        )

        customers = pd.DataFrame({
            "customer_id": [
                f"C{i:05d}" for i in range(1, n + 1)
            ],
            "age": age,
            "income_band": income_band,
            "customer_segment": customer_segment,
            "tenure_months": tenure_months,
            "active_product_count": active_product_count,
            "avg_balance_3m": avg_balance_3m,
            "monthly_app_logins_3m": monthly_app_logins_3m,
            "monthly_transactions_3m": monthly_transactions_3m,
            "credit_card_spend_3m": credit_card_spend_3m,
            "salary_account_flag": salary_account_flag,
            "savings_account_flag": savings_account_flag,
            "digital_engagement_score": np.round(
                digital_engagement_score, 2
            ),
            "recency_days": recency_days,
            "transaction_trend_3m": transaction_trend_3m,
            "app_login_trend_3m": app_login_trend_3m,
            "voucher_redemption_rate_12m": voucher_redemption_rate_12m,
            "campaign_response_rate_12m": campaign_response_rate_12m,
        })

        logger.info(
            "Customers dataset generated: %s rows",
            len(customers),
        )

        return customers
# 4. create a function for offers table 
    def generate_offers (self) -> pd.DataFrame:
        logger.info ("Generating offers dataset...")
        offer = {
            "offer_id": ["O001", "O002", "O003", "O004"],
            "offer_name": ["Spa Discount", "E-commerce Discount", "Utility Discount", "Premium Dining"],
            "offer_category": ["Beauty", "Shopping", "Shopping", "Shopping"],
            "voucher_value": [100, 50, 30, 120],
            "estimated_cost": [50, 25, 15, 60],
            "max_inventory": [2000, 5000, 3000, 1000]
        }
        offers = pd. DataFrame (offer)
        logger.info("Offers dataset generated: %s rows", len(offers))
        return offers
# 5. create a function for candidates table 
    def generate_candidates (self, 
                             customers : pd.DataFrame,
                             offers : pd.DataFrame,
                             ) ->pd. DataFrame:
        logger.info("Generating customer-offer candidates...")

        candidates = pd.merge (customers, offers, how = "cross",)
        # eligible_flag
        # Điều kiện nền chung cho mọi offer
        base_eligible = (candidates["age"] >= 18) & (candidates["tenure_months"] >= 3)
        # Điều kiện riêng theo từng offer_id (ví dụ dựa trên hành vi/phân khúc sẵn có)
        offer_cond = (
        # O001 (Spa Discount): ưu tiên khách có chi tiêu thẻ hoặc số dư khá
            ((candidates["offer_id"] == "O001") & (candidates["credit_card_spend_3m"] >= 1000))
            # O002 (E-commerce Discount): điều kiện rộng nhất (chỉ cần dùng app thường xuyên)
            | ((candidates["offer_id"] == "O002") & (candidates["monthly_app_logins_3m"] >= 3))
            # O003 (Utility Discount): yêu cầu thâm niên từ 6 tháng trở lên
            | ((candidates["offer_id"] == "O003") & (candidates["tenure_months"] >= 6))
            # O004 (Premium Dining): offer cao cấp, yêu cầu thu nhập hoặc chi tiêu thẻ cao
            | (
                (candidates["offer_id"] == "O004")
                & (candidates["tenure_months"] >= 12)
                & (candidates["credit_card_spend_3m"] >= 3000)
            )
        )
        candidates["eligible_flag"] = (base_eligible & offer_cond).astype(int)

        baseline_score = (
            -2.5
            + 0.025 * candidates ["digital_engagement_score"]
            + 0.015 * candidates ["monthly_transactions_3m"]
            + + 0.010 * candidates["active_product_count"]
            - 0.015 * candidates["recency_days"]
            + 1.0 * candidates["campaign_response_rate_12m"]
            + 0.5 * candidates["voucher_redemption_rate_12m"]
        )
        baseline_probability = 1 / (
            1 + np.exp(-baseline_score)
        )
        offer_effect = np.select(
            [
                (
                    (candidates["offer_id"] == "O001")
                    & (candidates["customer_segment"] == "Affluent")
                ),
                (
                    (candidates["offer_id"] == "O002")
                    & (candidates["customer_segment"] == "Young Digital")
                ),
                (
                    (candidates["offer_id"] == "O003")
                    & (candidates["salary_account_flag"])
                ),
                (
                    (candidates["offer_id"] == "O004")
                    & (candidates["customer_segment"] == "Mass Market")
                ),
            ],
            [0.50, 0.60, 0.40, 0.45],
            default=0.20,
        )
        offer_effect = (
            offer_effect + self.rng.normal (0, 0.15, size=len(candidates))
        )
        with_offer_score = baseline_score + offer_effect
        with_offer_probability = 1 / (
            1 + np.exp (-with_offer_score)
        )
        candidates ["baseline_conversion_probability"] = (baseline_probability)
        candidates["conversion_probability_with_offer"] = (with_offer_probability)
        candidates["expected_incremental_conversion"] = (
            with_offer_probability - baseline_probability
        )
        candidates["expected_cost"] = candidates["estimated_cost"]
        candidates = candidates [
            [
                "customer_id",
                "offer_id",
                "eligible_flag",
                "baseline_conversion_probability",
                "conversion_probability_with_offer",
                "expected_incremental_conversion",
                "expected_cost",
            ]
        ]
        probability_columns = [
            "baseline_conversion_probability",
            "conversion_probability_with_offer",
            "expected_incremental_conversion",
        ]
        candidates[probability_columns] = candidates[
            probability_columns].round(4)
        logger.info(
            "Candidate dataset generated: %s rows",
            len(candidates),
        )
        return candidates 
# 6. create a function for saving tables
    def save_datasets (
        self,
        customers: pd.DataFrame,
        offers: pd.DataFrame,
        candidates:  pd.DataFrame
    ) -> None:
        logger.info("Saving datasets...")
        datasets = {
            "customers.csv": customers,
            "offers.csv": offers,
            "customer_offer_candidates.csv": candidates
            #"campaign_outcomes.csv": outcomes,
        }
        for filename, df in datasets.items():
            file_path = self.output_dir / filename
            df.to_csv(file_path, index = False,)
            logger.info(
                "Saved %s | %s rows | %s",
                filename,
                len(df),
                file_path,
            )
# 6. create a function running (operator) 
    def run(self) -> None:
        logger.info("Starting data generation pipeline...")
        customers = self.generate_customers()
        offers = self.generate_offers()
        candidates = self.generate_candidates (
            customers, 
            offers,
        )
        self.save_datasets(
            customers,
            offers,
            candidates,
        )
        logger.info("Data generation completed successfully.")
# 7. call the object and apply funtion run for object 
if __name__=="__main__":
    generator = SyntheticDataGenerator(
        n_customers = 10_000,
        seed = 42,
    )
    generator.run()