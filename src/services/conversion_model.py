"""Hybrid ML (NumPy + SciPy L2 Logistic Regression) + Heuristic Conversion Likelihood Engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from src.config import get_settings
from src.data.database import fetch_historical_outcomes
from src.data.models import Customer, RMInteractionNote
from src.services.customer_analytics import CustomerAnalytics

FEATURE_COLUMNS = [
    "monthly_income",
    "avg_monthly_balance",
    "aum",
    "credit_score",
    "relationship_tenure_months",
    "dti_ratio",
    "credit_card_utilization_pct",
    "big_ticket_spend_90d",
    "balance_trend_pct",
    "has_life_event_signal",
    "last_contact_days_ago",
    "existing_product_count",
]

FEATURE_LABELS = {
    "monthly_income": "Strong monthly income capacity",
    "avg_monthly_balance": "Healthy average balance buffer",
    "aum": "Deep total relationship AUM",
    "credit_score": "High creditworthiness profile",
    "relationship_tenure_months": "Long-standing bank relationship tenure",
    "dti_ratio": "Low debt-to-income (DTI) headroom",
    "credit_card_utilization_pct": "Moderate revolving card utilization",
    "big_ticket_spend_90d": "Elevated 90-day big-ticket spend signal",
    "balance_trend_pct": "Recent cashflow liquidity movement",
    "has_life_event_signal": "Active RM life-event liquidity trigger",
    "last_contact_days_ago": "Recent RM engagement recency",
    "existing_product_count": "Multi-product relationship depth",
}


class ConversionPrediction(BaseModel):
    customer_id: str
    target_product: str
    probability: float
    probability_pct: int
    band: str
    ml_score: float
    heuristic_score: float
    top_drivers: list[str]


def _stratified_split(
    X: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    n_pos_test = max(1, int(round(len(pos_idx) * test_ratio)))
    n_neg_test = max(1, int(round(len(neg_idx) * test_ratio)))

    test_idx = np.concatenate([pos_idx[:n_pos_test], neg_idx[:n_neg_test]])
    train_idx = np.concatenate([pos_idx[n_pos_test:], neg_idx[n_neg_test:]])
    rng.shuffle(test_idx)
    rng.shuffle(train_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _roc_auc_score(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_scores, method="average")
    auc = (np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _fit_l2_logistic(
    X_std: np.ndarray, y: np.ndarray, l2_reg: float = 1.0
) -> tuple[np.ndarray, float]:
    n_samples, n_features = X_std.shape

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:n_features]
        b = params[n_features]
        logits = X_std @ w + b
        probs = expit(logits)
        eps = 1e-12
        bce = -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
        reg_loss = 0.5 * (l2_reg / n_samples) * float(np.sum(w * w))
        loss = float(bce + reg_loss)

        diff = (probs - y) / n_samples
        grad_w = X_std.T @ diff + (l2_reg / n_samples) * w
        grad_b = float(np.sum(diff))
        grad = np.concatenate([grad_w, [grad_b]])
        return loss, grad

    init_params = np.zeros(n_features + 1, dtype=np.float64)
    res = minimize(loss_and_grad, init_params, method="L-BFGS-B", jac=True, options={"maxiter": 1000})
    return res.x[:n_features], float(res.x[n_features])


class ConversionModelService:
    """Trains/loads a calibrated L2-regularized Logistic Regression model and blends domain rules."""

    def __init__(self, database_url: str | None = None, artifact_path: str | None = None) -> None:
        settings = get_settings()
        self.database_url = database_url
        self.artifact_path = Path(artifact_path or settings.model_artifact_path)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.metrics: dict[str, float] = {}

    def ensure_trained(self, force_retrain: bool = False) -> dict[str, float]:
        """Load persisted JSON model parameters or train on SQLite historical outcomes."""
        if not force_retrain and self.weights is not None:
            return self.metrics

        if not force_retrain and self.artifact_path.exists():
            payload = json.loads(self.artifact_path.read_text(encoding="utf-8"))
            self.mean = np.asarray(payload["mean"], dtype=np.float64)
            self.std = np.asarray(payload["std"], dtype=np.float64)
            self.weights = np.asarray(payload["weights"], dtype=np.float64)
            self.bias = float(payload["bias"])
            self.metrics = payload["metrics"]
            return self.metrics

        rows = fetch_historical_outcomes(self.database_url)
        if len(rows) < 20:
            raise RuntimeError("Insufficient historical campaign outcomes to train conversion model.")

        X = np.array(
            [[getattr(r, col) for col in FEATURE_COLUMNS] for r in rows],
            dtype=np.float64,
        )
        y = np.array([r.converted_personal_loan for r in rows], dtype=np.float64)

        X_train, X_test, y_train, y_test = _stratified_split(X, y, test_ratio=0.2, seed=42)

        mean = np.mean(X_train, axis=0)
        std = np.std(X_train, axis=0)
        std = np.where(std < 1e-8, 1.0, std)

        X_train_std = (X_train - mean) / std
        X_test_std = (X_test - mean) / std

        weights, bias = _fit_l2_logistic(X_train_std, y_train, l2_reg=1.0)
        test_probs = expit(X_test_std @ weights + bias)
        test_preds = (test_probs >= 0.5).astype(np.float64)

        metrics = {
            "roc_auc": round(_roc_auc_score(y_test, test_probs), 4),
            "accuracy": round(float(np.mean(test_preds == y_test)), 4),
            "training_rows": float(len(rows)),
            "positive_rate": round(float(np.mean(y)), 4),
        }

        self.mean = mean
        self.std = std
        self.weights = weights
        self.bias = bias
        self.metrics = metrics

        self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_path.write_text(
            json.dumps(
                {
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                    "weights": weights.tolist(),
                    "bias": bias,
                    "metrics": metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return metrics

    @staticmethod
    def _has_loan_life_event(notes: list[RMInteractionNote]) -> tuple[bool, str | None]:
        loan_tags = {
            "Home Renovation",
            "Child Overseas Education",
            "Medical Practice Upgrade",
            "Planned Medical Procedure",
            "Family Wedding",
            "Working Capital Bridge",
        }
        for n in notes:
            if n.life_event_tag in loan_tags:
                return True, n.life_event_tag
        return False, None

    @staticmethod
    def _note_tags(notes: list[RMInteractionNote]) -> set[str]:
        return {n.life_event_tag for n in notes if n.life_event_tag and n.life_event_tag != "None"}

    def _predict_personal_loan(
        self,
        customer: Customer,
        analytics: CustomerAnalytics,
        notes: list[RMInteractionNote],
        target_product: str,
    ) -> ConversionPrediction:
        self.ensure_trained()
        assert self.mean is not None and self.std is not None and self.weights is not None

        has_event, event_tag = self._has_loan_life_event(notes)
        products = json.loads(customer.existing_products_json or "[]")

        vec = np.array(
            [
                customer.monthly_income,
                customer.avg_monthly_balance,
                customer.aum,
                customer.credit_score,
                customer.relationship_tenure_months,
                analytics.dti_ratio,
                customer.credit_card_utilization_pct,
                analytics.big_ticket_spend_90d,
                analytics.balance_trend_pct,
                1 if has_event else 0,
                customer.last_contact_days_ago,
                len(products),
            ],
            dtype=np.float64,
        )

        z = (vec - self.mean) / self.std
        ml_prob = float(expit(float(np.dot(z, self.weights) + self.bias)))

        # Domain heuristics (0..1)
        heuristic = 0.25
        heuristic_drivers: list[str] = []

        if has_event and event_tag:
            heuristic += 0.28
            heuristic_drivers.append(f"RM note highlights '{event_tag}' liquidity need")
        if analytics.big_ticket_spend_90d >= 150000:
            heuristic += 0.20
            heuristic_drivers.append(
                f"INR {analytics.big_ticket_spend_90d:,.0f} big-ticket spend in last 90 days"
            )
        if analytics.dti_ratio <= 0.35 and customer.credit_score >= 750:
            heuristic += 0.16
            heuristic_drivers.append(
                f"Strong underwriting headroom (DTI {analytics.dti_ratio:.0%})"
            )
        if customer.last_contact_days_ago <= 15:
            heuristic += 0.08
            heuristic_drivers.append(
                f"Active RM engagement ({customer.last_contact_days_ago} days ago)"
            )

        note_tags = self._note_tags(notes)
        if "FD Maturity & Surplus Liquidity" in note_tags and not has_event:
            heuristic -= 0.25
            ml_prob *= 0.45
        if customer.credit_score < 700 or analytics.dti_ratio > 0.55:
            heuristic = min(heuristic, 0.15)
            ml_prob = min(ml_prob, 0.20)
        if target_product == "topup_loan" and "Personal Loan" in products:
            heuristic += 0.08
            heuristic_drivers.append("Existing clean Personal Loan relationship for Top-Up")

        heuristic = max(0.02, min(0.98, heuristic))
        blended = round(max(0.02, min(0.97, 0.70 * ml_prob + 0.30 * heuristic)), 4)

        contribs = z * self.weights
        top_idx = np.argsort(contribs)[::-1]
        ml_drivers: list[str] = []
        for idx in top_idx:
            if contribs[idx] > 0.12 and len(ml_drivers) < 3:
                col = FEATURE_COLUMNS[int(idx)]
                ml_drivers.append(FEATURE_LABELS[col])

        combined_drivers = []
        for d in heuristic_drivers + ml_drivers:
            if d not in combined_drivers:
                combined_drivers.append(d)

        if not combined_drivers:
            combined_drivers = ["Standard eligibility metrics below high-propensity threshold"]

        return self._build_result(
            customer.customer_id, target_product, blended, ml_prob, heuristic, combined_drivers[:4]
        )

    def _predict_wealth_management(
        self,
        customer: Customer,
        analytics: CustomerAnalytics,
        notes: list[RMInteractionNote],
    ) -> ConversionPrediction:
        tags = self._note_tags(notes)
        drivers: list[str] = []
        score = 0.15

        if customer.avg_monthly_balance >= 1_500_000:
            score += 0.30
            drivers.append(f"High idle savings liquidity (Avg Balance INR {customer.avg_monthly_balance:,.0f})")
        if customer.aum >= 3_500_000:
            score += 0.22
            drivers.append(f"Substantial relationship AUM (INR {customer.aum:,.0f})")
        if analytics.dti_ratio <= 0.20:
            score += 0.15
            drivers.append(f"Low debt appetite (DTI {analytics.dti_ratio:.0%}) favors investment advisory")
        if "FD Maturity & Surplus Liquidity" in tags:
            score += 0.18
            drivers.append("RM note confirms upcoming FD maturity / surplus cash deployment")
        elif "International Travel" in tags and customer.avg_monthly_balance >= 2_000_000:
            score += 0.08
            drivers.append("Affluent surplus cash alongside lifestyle profile")

        prob = round(max(0.05, min(0.96, score)), 4)
        return self._build_result(
            customer.customer_id,
            "wealth_management",
            prob,
            prob,
            prob,
            drivers[:4] or ["Moderate liquidity relative to Wealth Advisory threshold"],
        )

    def _predict_credit_card_upgrade(
        self,
        customer: Customer,
        analytics: CustomerAnalytics,
        notes: list[RMInteractionNote],
    ) -> ConversionPrediction:
        tags = self._note_tags(notes)
        products = json.loads(customer.existing_products_json or "[]")
        drivers: list[str] = []
        score = 0.15

        if customer.monthly_income >= 120000 and customer.credit_score >= 750:
            score += 0.25
            drivers.append("Meets Signature/Infinite Card income & credit tier")
        if analytics.travel_dining_spend_90d >= 120000:
            score += 0.28
            drivers.append(f"High 90-day Travel & Dining spend (INR {analytics.travel_dining_spend_90d:,.0f})")
        if "International Travel" in tags:
            score += 0.22
            drivers.append("RM note flags upcoming international travel & forex fee sensitivity")
        if "Basic Credit Card" in products or "Credit Card" not in products:
            score += 0.10
            drivers.append("Clear upgrade whitespace from current card holding")

        prob = round(max(0.05, min(0.95, score)), 4)
        return self._build_result(
            customer.customer_id,
            "credit_card_upgrade",
            prob,
            prob,
            prob,
            drivers[:4] or ["Limited travel/lifestyle card upgrade triggers"],
        )

    def predict(
        self,
        customer: Customer,
        analytics: CustomerAnalytics,
        notes: list[RMInteractionNote],
        target_product: str = "personal_loan",
    ) -> ConversionPrediction:
        normalized = (target_product or "personal_loan").strip().lower()
        if normalized == "wealth_management":
            return self._predict_wealth_management(customer, analytics, notes)
        if normalized == "credit_card_upgrade":
            return self._predict_credit_card_upgrade(customer, analytics, notes)
        return self._predict_personal_loan(customer, analytics, notes, normalized)

    @staticmethod
    def _build_result(
        customer_id: str,
        target_product: str,
        prob: float,
        ml_score: float,
        heuristic_score: float,
        drivers: list[str],
    ) -> ConversionPrediction:
        band = "High" if prob >= 0.70 else ("Medium" if prob >= 0.45 else "Low")
        return ConversionPrediction(
            customer_id=customer_id,
            target_product=target_product,
            probability=prob,
            probability_pct=int(round(prob * 100)),
            band=band,
            ml_score=round(ml_score, 4),
            heuristic_score=round(heuristic_score, 4),
            top_drivers=drivers,
        )
