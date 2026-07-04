# 3着以内確率予測アプリ（手入力・リンク共有用）

この版は、画面上で出馬表情報を手入力する Streamlit アプリです。ブラウザ利用者は CSV をアップロードしません。

使用モデルは `no_late_no_corner` です。以下は使いません。

- 馬体重
- 馬体重増減
- 斤量体重比
- 天気
- 馬場状態
- 当日人気
- 当日複勝人気
- ｺｰﾅｰ

## フォルダに置くファイル

最低限必要です。

```text
app.py
model_no_late_no_corner.joblib
requirements.txt
```

精度を保つには、同じフォルダに実データの `horse_profile.csv` も置いてください。

```text
horse_profile.csv
```

`horse_profile.csv` は、少なくとも `馬名S` と `horse_*` の過去成績特徴量を含む馬プロフィール表です。ファイル名をこの通りにすると、アプリが自動で読み込みます。ブラウザ画面でアップロードする必要はありません。

テンプレートは `horse_profile_template_no_late_no_corner.csv` です。

## ローカル起動

PowerShell でこのフォルダに移動して実行します。

```powershell
& "C:\Users\Owner\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m pip install -r requirements.txt
& "C:\Users\Owner\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run app.py
```

## リンク共有

1. GitHub に新しいリポジトリを作る。
2. `app.py`, `model_no_late_no_corner.joblib`, `requirements.txt`, `horse_profile.csv` をアップロードする。
3. Streamlit Community Cloud でその GitHub リポジトリを選ぶ。
4. Main file path を `app.py` にして Deploy する。
5. 発行されたURLを共有する。

`horse_profile.csv` をリポジトリに入れると、リンク利用者は馬名などを手入力するだけで予測できます。
