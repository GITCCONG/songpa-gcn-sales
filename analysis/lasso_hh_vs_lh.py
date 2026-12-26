"""GCN 오차율 클러스터(HH)와 이상치(LH 또는 HL)를 가르는 특성을 L1 로지스틱 회귀로 찾는다.

입력
  --index    : NAME, COType(HH/HL/LH/LL) 열이 있는 파일. ArcGIS 국지적 모란지수 결과를 내보낸 것.
  --features : NAME과 z-score로 표준화한 특성 열이 있는 파일. preprocessing/log_zscore.R 출력.
출력
  --out      : 전체 계수 CSV. 0이 아닌 계수만 담은 *_selected.csv도 함께 저장한다.

계수 부호: 양수면 HH(첫 번째 클래스) 쪽, 음수면 LH 또는 HL 쪽으로 기운다.
성능 지표는 같은 데이터로 학습하고 잰 값이라 일반화 성능이 아니라 해석용이다.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default="lasso_hh_vs_lh_coeffs.csv")
    args = ap.parse_args()

    idx = pd.read_csv(args.index)
    feat = pd.read_csv(args.features)
    if not {"NAME", "COType"}.issubset(idx.columns):
        raise ValueError("index 파일에 NAME, COType 열이 필요합니다")
    if "NAME" not in feat.columns:
        raise ValueError("features 파일에 NAME 열이 필요합니다")

    df = feat.merge(idx[["NAME", "COType"]], on="NAME", how="inner")
    labels = set(df["COType"].astype(str))
    if {"HH", "LH"}.issubset(labels):
        classes = ["HH", "LH"]
    elif {"HH", "HL"}.issubset(labels):
        classes = ["HH", "HL"]
    else:
        raise ValueError(f"HH와 LH(또는 HL)가 모두 있어야 합니다. 있는 값: {labels}")

    df = df[df["COType"].isin(classes)].copy()
    y = (df["COType"] == classes[0]).astype(int).values
    feature_cols = [c for c in df.columns if c not in {"NAME", "COType"}]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    print("classes:", classes, dict(df["COType"].value_counts()))

    clf = LogisticRegressionCV(
        Cs=np.logspace(-3, 3, 25),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        penalty="l1",
        solver="saga",
        scoring="roc_auc",
        max_iter=20000,
        class_weight="balanced",
        refit=True,
    )
    clf.fit(X, y)

    proba = clf.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print("best C:", clf.C_[0])
    print("in-sample accuracy:", round(accuracy_score(y, pred), 4))
    print("in-sample F1:", round(f1_score(y, pred), 4))
    print("in-sample ROC-AUC:", round(roc_auc_score(y, proba), 4))
    print(confusion_matrix(y, pred))

    coef = clf.coef_.ravel()
    out = pd.DataFrame({"feature": feature_cols, "coef": coef, "abs_coef": np.abs(coef)})
    out = out.sort_values("abs_coef", ascending=False)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    out[out["coef"] != 0].to_csv(args.out.replace(".csv", "_selected.csv"), index=False, encoding="utf-8-sig")
    print(f"selected {int((coef != 0).sum())} / {len(feature_cols)} features -> {args.out}")


if __name__ == "__main__":
    main()
