from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, precision_recall_curve, auc

from domain.evaluation_result import EvaluationResult
from dataset_pipeline import DatasetPipeline
from config import settings


class RandomForestModel:
    def __init__(self, random_state: int | None = None):
        self.random_state = random_state or settings.random_state

    def run(self, dataset_pipeline: DatasetPipeline) -> EvaluationResult:
        X_train, X_test, y_train, y_test = dataset_pipeline.split(
            test_size=0.3, use_cache=True
        )

        # RandomForest doesn't have a direct scale_pos_weight like XGBoost or LightGBM,
        # but we can use class_weight="balanced" or a custom weight.
        # For simplicity and evaluation purposes, we'll use "balanced".
        
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=10,
                        random_state=self.random_state,
                        n_jobs=-1,
                        class_weight="balanced"
                    ),
                ),
            ]
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = auc(recall, precision)

        return EvaluationResult.from_report(
            model_name="random_forest_v1",
            report_dict=classification_report(y_test, y_pred, output_dict=True),  # type: ignore
            pr_auc=pr_auc,  # type: ignore
        )
