# -*- coding: utf-8 -*-
"""
Manual-entry Streamlit app for JRA top-3 probability prediction.
Model: no_late_no_corner

Users do not upload CSV files in the browser.
The app automatically reads local files placed next to app.py:
- model_no_late_no_corner.joblib
- horse_profile.csv  # optional but strongly recommended
"""

from __future__ import annotations

from pathlib import Path
from datetime import date
import io

import joblib
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
MODEL_FILE = APP_DIR / "model_no_late_no_corner.joblib"
PROFILE_CANDIDATES = [
    APP_DIR / "horse_profile.csv",
    APP_DIR / "horse_profile_no_late_no_corner.csv",
]

LATE_OR_EXCLUDED_COLUMNS = [
    "馬体重", "馬体重増減", "斤量体重比", "天気", "馬場状態", "人気", "複勝人気", "ｺｰﾅｰ"
]

CURRENT_RACE_COLUMNS = [
    "日付S", "場所", "レース名", "クラス名", "馬名S", "性別", "年齢", "騎手", "斤量",
    "出走頭数", "枠番", "馬番", "芝・ダ", "距離", "コース区分", "調教師",
    "ブリンカー", "年齢限定", "性別限定",
]

DEFAULT_CLASS_OPTIONS = ["", "新馬", "未勝利", "１勝", "２勝", "３勝", "ｵｰﾌﾟﾝ", "L", "Ｇ３", "Ｇ２", "Ｇ１"]
DEFAULT_PLACES = ["東京", "中山", "京都", "阪神", "中京", "新潟", "福島", "小倉", "札幌", "函館"]
DEFAULT_SURFACE = ["芝", "ダ"]
DEFAULT_SEX = ["", "牡", "牝", "セ"]
DEFAULT_BLINKER = ["", "B"]
DEFAULT_AGE_LIMIT = ["", "２歳", "３歳", "３歳以上", "４歳以上"]
DEFAULT_SEX_LIMIT = ["", "牝"]


def read_csv_robust(path: Path) -> pd.DataFrame:
    data = path.read_bytes()
    last_error: Exception | None = None
    for enc in ["utf-8-sig", "utf-8", "cp932"]:
        try:
            return pd.read_csv(io.BytesIO(data), encoding=enc, low_memory=False)
        except Exception as e:
            last_error = e
    raise last_error if last_error else RuntimeError("CSV読み込みに失敗しました。")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def to_numeric_safe(s: pd.Series) -> pd.Series:
    x = s.astype("string")
    x = x.str.replace("kg", "", regex=False).str.strip()
    x = x.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    return pd.to_numeric(x, errors="coerce")


def add_month(df: pd.DataFrame, fallback_date: date) -> pd.DataFrame:
    df = df.copy()
    if "month" in df.columns:
        df["month"] = to_numeric_safe(df["month"])
    elif "日付S" in df.columns:
        dt = pd.to_datetime(df["日付S"], errors="coerce")
        df["month"] = dt.dt.month
    else:
        df["month"] = np.nan
    df["month"] = df["month"].fillna(fallback_date.month)
    return df


def find_profile_path() -> Path | None:
    for p in PROFILE_CANDIDATES:
        if p.exists():
            return p
    return None


@st.cache_resource
def load_model_bundle() -> dict:
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_horse_profile(profile_path_str: str) -> pd.DataFrame:
    df = read_csv_robust(Path(profile_path_str))
    return normalize_columns(df)


def make_base_race_table(
    n_horses: int,
    race_date: date,
    place: str,
    race_name: str,
    race_class: str,
    surface: str,
    distance: int,
    course_type: str,
    age_limit: str,
    sex_limit: str,
) -> pd.DataFrame:
    rows: list[dict] = []
    for i in range(1, n_horses + 1):
        rows.append({
            "日付S": race_date.strftime("%Y-%m-%d"),
            "場所": place,
            "レース名": race_name,
            "クラス名": race_class,
            "馬名S": "",
            "性別": "",
            "年齢": np.nan,
            "騎手": "",
            "斤量": np.nan,
            "出走頭数": n_horses,
            "枠番": np.nan,
            "馬番": i,
            "芝・ダ": surface,
            "距離": distance,
            "コース区分": course_type,
            "調教師": "",
            "ブリンカー": "",
            "年齢限定": age_limit,
            "性別限定": sex_limit,
        })
    return pd.DataFrame(rows, columns=CURRENT_RACE_COLUMNS)


def make_manual_history_table(race_df: pd.DataFrame, horse_history_features: list[str]) -> pd.DataFrame:
    cols = ["馬番", "馬名S"] + horse_history_features
    df = pd.DataFrame(index=race_df.index)
    df["馬番"] = race_df.get("馬番", pd.Series(index=race_df.index, dtype="float"))
    df["馬名S"] = race_df.get("馬名S", pd.Series(index=race_df.index, dtype="string"))
    for c in horse_history_features:
        df[c] = np.nan
    return df[cols]


def merge_horse_profile(
    race_df: pd.DataFrame,
    profile_df: pd.DataFrame | None,
    required_features: list[str],
    race_date: date,
) -> tuple[pd.DataFrame, int, int]:
    """Merge local horse_profile.csv by 馬名S. Returns merged df, matched horses, profile rows."""
    race_df = race_df.copy()
    if profile_df is None or "馬名S" not in profile_df.columns or "馬名S" not in race_df.columns:
        return race_df, 0, 0

    profile_df = normalize_columns(profile_df)
    useful_cols = [c for c in required_features if c in profile_df.columns and c != "馬名S"]
    extra_cols = []
    if "last_race_date" in profile_df.columns:
        extra_cols.append("last_race_date")
    if not useful_cols and not extra_cols:
        return race_df, 0, len(profile_df)

    prof = profile_df[["馬名S"] + useful_cols + extra_cols].copy()
    prof["馬名S"] = prof["馬名S"].astype("string").str.strip()
    prof = prof.dropna(subset=["馬名S"])
    prof = prof.drop_duplicates("馬名S", keep="last")

    race_df["馬名S"] = race_df["馬名S"].astype("string").str.strip()
    before_cols = set(race_df.columns)
    merged = race_df.merge(prof, on="馬名S", how="left", suffixes=("", "__profile"))

    matched = int(merged["馬名S"].isin(prof["馬名S"]).sum())

    # If the same feature existed before merge, fill missing values from profile value.
    for c in useful_cols:
        pc = f"{c}__profile"
        if pc in merged.columns:
            if c in before_cols:
                merged[c] = merged[c].where(merged[c].notna(), merged[pc])
                merged = merged.drop(columns=[pc])
            else:
                merged = merged.rename(columns={pc: c})

    # Compute days since last race if profile has last_race_date and model needs horse_days_since_last.
    if "horse_days_since_last" in required_features:
        if "horse_days_since_last" not in merged.columns:
            merged["horse_days_since_last"] = np.nan
        if "last_race_date" in merged.columns:
            last = pd.to_datetime(merged["last_race_date"], errors="coerce")
            current = pd.to_datetime(pd.Series([race_date] * len(merged)))
            calc_days = (current - last).dt.days
            merged["horse_days_since_last"] = merged["horse_days_since_last"].where(
                merged["horse_days_since_last"].notna(), calc_days
            )

    return merged, matched, len(prof)


def overlay_manual_history(race_df: pd.DataFrame, manual_history_df: pd.DataFrame, horse_history_features: list[str]) -> pd.DataFrame:
    df = race_df.copy()
    mh = manual_history_df.copy()
    for c in horse_history_features:
        if c not in mh.columns:
            continue
        # Manual entry overrides only when non-missing / non-empty.
        val = mh[c]
        if c.startswith("horse_") and c not in ["horse_prev_決め手", "horse_prev_脚質"]:
            val = to_numeric_safe(val)
        else:
            val = val.astype("string").str.strip().replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
        if c not in df.columns:
            df[c] = val
        else:
            df[c] = val.where(val.notna(), df[c])
    return df


def prepare_features(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
    fallback_date: date,
) -> tuple[pd.DataFrame, list[str]]:
    df = normalize_columns(df)
    df = add_month(df, fallback_date=fallback_date)
    df = df.drop(columns=[c for c in LATE_OR_EXCLUDED_COLUMNS if c in df.columns], errors="ignore")

    required = numeric_features + categorical_features
    missing = [c for c in required if c not in df.columns]
    for c in missing:
        df[c] = np.nan

    for c in numeric_features:
        df[c] = to_numeric_safe(df[c])

    for c in categorical_features:
        df[c] = df[c].astype("string").str.strip()
        df[c] = df[c].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})

    return df[required], missing


def percent(x: float) -> str:
    if pd.isna(x):
        return ""
    return f"{x * 100:.1f}%"


def result_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        "レース内予測順位", "予測Top3", "馬番", "枠番", "馬名S", "三着以内確率表示",
        "騎手", "調教師", "性別", "年齢", "斤量", "クラス名", "芝・ダ", "距離",
    ]
    return [c for c in cols if c in df.columns]


def main() -> None:
    st.set_page_config(page_title="3着以内確率予測", layout="wide")
    st.title("3着以内確率予測")
    st.caption("直前情報なし・ｺｰﾅｰなしモデル。リンク利用者はCSVアップロード不要。")

    if not MODEL_FILE.exists():
        st.error("model_no_late_no_corner.joblib が見つかりません。app.py と同じフォルダに置いてください。")
        st.stop()

    try:
        bundle = load_model_bundle()
    except Exception as e:
        st.error("モデルの読み込みに失敗しました。requirements.txt の scikit-learn バージョンを確認してください。")
        st.exception(e)
        st.stop()

    model = bundle["model"]
    numeric_features = list(bundle["numeric_features"])
    categorical_features = list(bundle["categorical_features"])
    required_features = numeric_features + categorical_features
    horse_history_features = [c for c in required_features if c.startswith("horse_")]

    profile_path = find_profile_path()
    profile_df = None
    if profile_path is not None:
        try:
            profile_df = load_horse_profile(str(profile_path))
        except Exception as e:
            st.warning(f"{profile_path.name} を読めませんでした。馬履歴特徴量なしで予測します。")
            st.exception(e)
            profile_df = None

    with st.sidebar:
        st.header("モデル設定")
        st.write("使用モデル: no_late_no_corner")
        st.write(f"best C: {bundle.get('best_C', '')}")
        if profile_path is None:
            st.warning("horse_profile.csv が未配置です。馬名による履歴自動結合は使われません。")
        else:
            st.success(f"{profile_path.name} を自動読込")
        st.divider()
        st.write("除外変数")
        st.code(", ".join(LATE_OR_EXCLUDED_COLUMNS), language="text")

    st.subheader("レース情報")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        race_date = st.date_input("日付", value=date.today())
        place = st.selectbox("場所", DEFAULT_PLACES, index=0)
    with c2:
        race_name = st.text_input("レース名", value="")
        race_class = st.selectbox("クラス名", DEFAULT_CLASS_OPTIONS, index=0)
    with c3:
        n_horses = st.number_input("出走頭数", min_value=1, max_value=18, value=16, step=1)
        surface = st.selectbox("芝・ダ", DEFAULT_SURFACE, index=0)
    with c4:
        distance = st.number_input("距離", min_value=800, max_value=5000, value=1600, step=100)
        course_type = st.text_input("コース区分", value="")

    c5, c6 = st.columns(2)
    with c5:
        age_limit = st.selectbox("年齢限定", DEFAULT_AGE_LIMIT, index=0)
    with c6:
        sex_limit = st.selectbox("性別限定", DEFAULT_SEX_LIMIT, index=0)

    base_df = make_base_race_table(
        int(n_horses), race_date, place, race_name, race_class,
        surface, int(distance), course_type, age_limit, sex_limit,
    )

    st.subheader("各馬の出馬表情報")
    st.write("馬名S が horse_profile.csv と一致すると、過去成績特徴量を自動結合します。")
    race_df = st.data_editor(
        base_df,
        num_rows="fixed",
        use_container_width=True,
        hide_index=True,
        column_config={
            "性別": st.column_config.SelectboxColumn(options=DEFAULT_SEX),
            "年齢": st.column_config.NumberColumn(step=1, min_value=2, max_value=12),
            "斤量": st.column_config.NumberColumn(step=0.5, min_value=40.0, max_value=70.0),
            "枠番": st.column_config.NumberColumn(step=1, min_value=1, max_value=8),
            "馬番": st.column_config.NumberColumn(step=1, min_value=1, max_value=18),
            "ブリンカー": st.column_config.SelectboxColumn(options=DEFAULT_BLINKER),
        },
        key="race_editor",
    )

    with st.expander("馬履歴特徴量を手入力で補完する（通常は不要）"):
        st.write("horse_profile.csv にない馬だけを補う用途。空欄はモデル内で欠損処理されます。")
        history_df = make_manual_history_table(race_df, horse_history_features)
        manual_history_df = st.data_editor(
            history_df,
            num_rows="fixed",
            use_container_width=True,
            hide_index=True,
            key="history_editor",
        )

    if st.button("予測する", type="primary"):
        if "馬名S" not in race_df.columns or race_df["馬名S"].astype("string").str.strip().eq("").all():
            st.error("少なくとも馬名Sを入力してください。")
            st.stop()

        merged_df, matched, profile_n = merge_horse_profile(race_df, profile_df, required_features, race_date)
        merged_df = overlay_manual_history(merged_df, manual_history_df, horse_history_features)
        X, missing = prepare_features(merged_df, numeric_features, categorical_features, fallback_date=race_date)

        # Features that are absent or entirely missing after merge/manual input.
        unavailable = [c for c in required_features if c in X.columns and X[c].isna().all()]
        unavailable_history = [c for c in unavailable if c.startswith("horse_")]

        try:
            proba = model.predict_proba(X)[:, 1]
        except Exception as e:
            st.error("予測に失敗しました。入力値かモデル環境を確認してください。")
            st.exception(e)
            st.stop()

        result = merged_df.copy()
        result["三着以内確率"] = proba
        result["レース内予測順位"] = pd.Series(proba).rank(method="first", ascending=False).astype(int).to_numpy()
        result["予測Top3"] = result["レース内予測順位"] <= 3
        result["三着以内確率表示"] = result["三着以内確率"].map(percent)
        result = result.sort_values("レース内予測順位")

        st.subheader("予測結果")
        if profile_df is not None:
            st.info(f"馬プロフィール照合: {matched}/{len(race_df)}頭一致（profile内 {profile_n}頭）")
        if unavailable_history:
            st.warning(
                "全頭で欠損している馬履歴特徴量があります。予測は可能ですが、精度は低下します。"
                f" 例: {', '.join(unavailable_history[:8])}"
            )

        cols = result_columns(result)
        st.dataframe(result[cols], use_container_width=True, hide_index=True)

        st.subheader("予測上位3頭")
        st.dataframe(result[result["予測Top3"]][cols], use_container_width=True, hide_index=True)

        csv = result.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "予測結果CSVを保存",
            data=csv,
            file_name="prediction_no_late_no_corner_manual.csv",
            mime="text/csv",
        )

        with st.expander("モデルが要求している特徴量"):
            st.write("数値変数")
            st.code(", ".join(numeric_features), language="text")
            st.write("カテゴリ変数")
            st.code(", ".join(categorical_features), language="text")


if __name__ == "__main__":
    main()
