# leakage-lab

同じ実験から切り出した窓を train と test の両方に混ぜると、交差検証の精度は水増しされます。
この小さな実験では、公開されている CNC 工具摩耗データで、その差を実際に測ります。

- 窓をランダムに 5 分割 … accuracy **0.701**
- 実験ごとに分割（GroupKFold）… accuracy **0.449**
- 差の **0.252** が、窓をランダムに分けたことで評価に乗っていた甘さの目安

さらに `LeaveOneGroupOut` で 18 実験を 1 つずつ伏せると、当たりは実験によって 0 〜 1 まで
乱高下します。モデルが「摩耗」よりも「どの実験か」を手がかりにしている様子が見えてきます。

解説記事: <https://zenn.dev/logicia32/articles/2026-07-17-data-leakage>

## データについて（同梱していません）

使用データは University of Michigan SMART Lab の "CNC Mill Tool Wear"（2018）です。
**ライセンス表記がないため、このリポジトリにはデータを同梱していません。** 各自で入手してください。

1. <https://github.com/SaeedShurrab/Tool-Wear-Detection-in-CNC-Milling-Operartions> を開く
2. `Code` → `Download ZIP` でリポジトリの zip を落とす
   （`Tool-Wear-Detection-in-CNC-Milling-Operartions-master.zip` という名前で保存されます）
3. その zip の場所をスクリプトに渡す（解凍は不要）

データ本体の再配布は避け、利用時は出典を明記してください。利用条件は配布元で確認してください。

## 使い方

```bash
pip install -r requirements.txt

python leakage.py path/to/Tool-Wear-Detection-in-CNC-Milling-Operartions-master.zip
# 図も書き出す場合
python leakage.py path/to/...master.zip --plot
```

`CNC_ZIP` 環境変数でも渡せます。出力は交差検証の比較・混同行列・実験ごとの当たり、
`--plot` を付けると `leak_concept.png` / `gap.png` / `per_experiment.png` の 3 枚を保存します。

## しくみ（`leakage.py`）

1. 各実験の実切削区間から、各軸・主軸の電流と電力（5 系統）を短い窓に切る
2. 窓ごとに時間領域の特徴量（RMS・尖度・波高率・peak-to-peak）を計算
3. (A) 窓をランダムに分割、(B) 実験ごとに分割（GroupKFold）の 2 通りで交差検証
4. `LeaveOneGroupOut` で実験ごとの当たりを並べる

分類器はランダムフォレスト（300 本、`random_state=42`）です。

## 出典

University of Michigan SMART Lab, "CNC Mill Tool Wear" dataset (2018).
GitHub mirror: <https://github.com/SaeedShurrab/Tool-Wear-Detection-in-CNC-Milling-Operartions>

## ライセンス

このリポジトリの**コード**は MIT ライセンス（`LICENSE`）です。データセットは含まれておらず、
その利用条件は上記の配布元に従ってください。
