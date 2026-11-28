"""Model B: proxy source attribution.

``SourceAttributionModel`` combines TreeSHAP feature-group shares with pollutant
fingerprint rules, blends them with fixed documented weights, and produces the
dashboard contract: shares that sum to 1 plus a PM2.5 range and confidence label.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.attribution.model_b import (
    SOURCE_FEATURE_GROUPS,
    SOURCES,
    _group_shap,
    blend_shares,
    fingerprint_shares,
    to_source_shares_df,
)
from src.models.pm25_field import PM25FieldModel
from src.utils.confidence import confidence_label


@dataclass
class SourceAttributionModel:
    """Blend SHAP groups with fingerprint rules into source shares.

    Parameters
    ----------
    pm25_model : fitted ``PM25FieldModel`` (optional). If absent, only the
        fingerprint rules are used and the range falls back to a fixed band.
    shap_weight : weight of SHAP shares in the blend (0-1).
    feature_names : optional override for the SHAP feature list.
    """

    pm25_model: PM25FieldModel | None = None
    shap_weight: float = 0.6
    feature_names: list[str] | None = None

    # ----------------------------------------------------------- SHAP batch
    def _shap_batch(self, df: pd.DataFrame) -> np.ndarray | None:
        """Return an (n_rows, n_sources) array of SHAP shares, or None."""
        if self.pm25_model is None or self.pm25_model.model is None:
            return None
        try:
            import shap  # type: ignore
        except Exception:  # noqa: BLE001
            return None

        feats = self.feature_names or self.pm25_model.feature_cols
        feats = [c for c in feats if c in df.columns]
        if not feats:
            return None
        X = df[feats].fillna(0.0)
        try:
            explainer = shap.TreeExplainer(self.pm25_model.model)
            sv = explainer.shap_values(X)
            if isinstance(sv, list):
                sv = sv[0]
            sv = np.asarray(sv)
            if sv.ndim == 1:
                sv = sv[None, :]
        except Exception:  # noqa: BLE001
            return None

        out = np.empty((len(df), len(SOURCES)), dtype=float)
        for i, row in enumerate(sv):
            shares = _group_shap(row, feats)
            out[i] = [shares[s] for s in SOURCES]
        return out

    # ------------------------------------------------------------- attribute
    def attribute(self, features: pd.DataFrame) -> pd.DataFrame:
        """Attribute PM2.5 for every row of a feature table.

        Returns the dashboard contract with columns:
        ward, ts, Traffic, Dust, Burning, Industry, Regional smoke,
        pm25, lo, hi, dominant, confidence.
        """
        if "ward" not in features.columns:
            raise ValueError("features must contain a 'ward' column")

        shap_matrix = self._shap_batch(features)
        pm25 = features["pm25"].to_numpy(float) if "pm25" in features.columns else None
        interval = self.pm25_model.predict_interval(features) if self.pm25_model is not None else None
        if interval is not None and getattr(self.pm25_model, "target_col", "pm25") == "residual":
            if "pm25_idw" in features.columns:
                baseline = features["pm25_idw"].to_numpy(float)
                for col in ("pm25", "lo", "hi"):
                    interval[col] = np.maximum(interval[col].to_numpy(float) + baseline, 0.0)
            elif pm25 is not None:
                for col in ("pm25", "lo", "hi"):
                    interval[col] = np.maximum(interval[col].to_numpy(float) + pm25, 0.0)

        rows: list[dict] = []
        for i, (_, row) in enumerate(features.iterrows()):
            fp = fingerprint_shares(row)
            if shap_matrix is not None:
                shap = {s: float(shap_matrix[i, j]) for j, s in enumerate(SOURCES)}
                shares = blend_shares(shap, fp, self.shap_weight)
            else:
                shares = fp

            if interval is not None:
                base = float(pm25[i]) if pm25 is not None else float(interval["pm25"].iloc[i])
                lo, hi = float(interval["lo"].iloc[i]), float(interval["hi"].iloc[i])
            else:
                base = float(pm25[i]) if pm25 is not None else float(row.get("pm25", 0) or 0)
                has_station = bool(row.get("has_station", False))
                lo, hi = (base * 0.90, base * 1.10) if has_station else (base * 0.78, base * 1.24)

            rec = {"ward": row["ward"]}
            if "ts" in features.columns:
                rec["ts"] = row["ts"]
            rec.update(shares)
            rec.update({"pm25": base, "lo": lo, "hi": hi,
                        "confidence": confidence_label(lo, hi)})
            rows.append(rec)

        return to_source_shares_df(rows)


__all__ = ["SOURCE_FEATURE_GROUPS", "SourceAttributionModel", "confidence_label"]
