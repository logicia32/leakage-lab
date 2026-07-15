#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
leakage.py -- 同じ実験の窓を train/test に混ぜると精度は水増しされる、を測る。

公開データ: CNC Mill Tool Wear (University of Michigan SMART Lab, 2018)
  18 実験ぶんのフライス加工ドライブ信号から「工具が摩耗しているか」を当てる二値分類。
  worn 10 / unworn 8。各実験は 48 チャンネルの制御信号を約 100 ms 周期で記録している。

このスクリプトがすること:
  1. 各実験の信号を短い窓に切り、窓ごとに時間領域の特徴量を計算する。
  2. (A) 窓をランダムに 5 分割して交差検証する  -> 同じ実験が train と test の両方に入る。
  3. (B) 実験ごとに分割して交差検証する (GroupKFold) -> test は「初めて見る実験」だけ。
  4. LeaveOneGroupOut で、18 実験を 1 つずつ伏せたときの当たり方を並べる。

(A) と (B) の差が、データ漏えい (leakage) の大きさそのもの。

データは同梱していない (元データにライセンス表記がないため)。README の手順で各自ダウンロードし、
master.zip の場所を渡す:
    python leakage.py path/to/master.zip
    CNC_ZIP=path/to/master.zip python leakage.py
    python leakage.py path/to/master.zip --plot   # 図も書き出す (matplotlib が要る)

出典: University of Michigan SMART Lab "CNC Mill Tool Wear".
      GitHub ミラー: github.com/SaeedShurrab/Tool-Wear-Detection-in-CNC-Milling-Operartions
"""
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    GroupKFold,
    LeaveOneGroupOut,
    cross_val_predict,
)
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

# zip の中の実データが置かれているフォルダ
BASE = "Tool-Wear-Detection-in-CNC-Milling-Operartions-master/tool-wear-detection-in-cnc-mill/"

# 使う信号: 各軸と主軸の出力電流・出力電力 (負荷の代理になる遅い制御信号)
SIGNALS = [
    "X1_OutputCurrent",
    "Y1_OutputCurrent",
    "Z1_OutputCurrent",
    "S1_OutputCurrent",
    "S1_OutputPower",
]
WINDOW, STEP = 40, 20  # 窓長と送り幅 (行数)。信号は遅いので短い窓で十分
SEED = 42


def time_features(w):
    """1 チャンネルぶんの窓から、窓長に依存しない時間領域の 4 特徴量を返す。

    直流成分を引いたあとの RMS は標準偏差と一致するので、std は入れていない
    (両方入れると同じ値の特徴が重複するだけ)。
    """
    w = np.asarray(w, float)
    w = w - w.mean()  # 直流成分を除く
    rms = np.sqrt(np.mean(w ** 2))
    return [
        rms,                                # 振動エネルギーの大きさ
        kurtosis(w, fisher=False),          # 尖度 (衝撃に敏感)
        np.max(np.abs(w)) / (rms + 1e-12),  # 波高率
        np.ptp(w),                          # peak-to-peak
    ]


def build_dataset(zip_path):
    """zip を読み、(特徴量 X, ラベル y, 実験番号 groups) を作る。"""
    with zipfile.ZipFile(zip_path) as zf:
        meta = pd.read_csv(io.BytesIO(zf.read(BASE + "train.csv")))
        label_of = dict(zip(meta["No"], meta["tool_condition"]))
        print(f"実験の内訳: {meta['tool_condition'].value_counts().to_dict()}")

        X, y, groups = [], [], []
        for no in meta["No"]:
            df = pd.read_csv(io.BytesIO(zf.read(BASE + f"experiment_{no:02d}.csv")))
            # 実際に削っている区間 (Layer 工程) だけ残す。空走行や段取りは捨てる
            df = df[df["Machining_Process"].astype(str).str.contains("Layer")]
            if len(df) < WINDOW:
                continue
            sig = df[SIGNALS].to_numpy(float)  # (rows, 5)
            for s in range(0, len(sig) - WINDOW + 1, STEP):
                win = sig[s:s + WINDOW]
                feat = np.concatenate([time_features(win[:, c]) for c in range(win.shape[1])])
                X.append(feat)
                y.append(label_of[no])
                groups.append(no)  # この窓がどの実験から来たか

    return np.array(X), np.array(y), np.array(groups)


def main():
    zip_path = None
    plot = False
    for a in sys.argv[1:]:
        if a == "--plot":
            plot = True
        else:
            zip_path = a
    zip_path = zip_path or os.environ.get("CNC_ZIP", "data/master.zip")
    if not os.path.exists(zip_path):
        sys.exit(
            f"[ERROR] master.zip が見つかりません: {zip_path}\n"
            "        README の手順でデータをダウンロードし、その zip の場所を渡してください。\n"
            "        例: python leakage.py path/to/master.zip"
        )

    print(f"読み込み: {zip_path}")
    X, y, groups = build_dataset(zip_path)
    dist = dict(zip(*np.unique(y, return_counts=True)))
    print(f"窓の数={len(y)}  特徴量の次元={X.shape[1]}  実験数={len(set(groups))}  クラス分布={dist}\n")

    clf = RandomForestClassifier(n_estimators=300, random_state=SEED)

    # (A) 窓をランダムに 5 分割 -> 同じ実験が train/test の両方に入る (漏えいあり)
    pred_leak = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    acc_leak = accuracy_score(y, pred_leak)
    f1_leak = f1_score(y, pred_leak, average="macro")

    # (B) 実験ごとに分割 -> test は初めて見る実験だけ (正直な評価)
    pred_grp = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=5))
    acc_grp = accuracy_score(y, pred_grp)
    f1_grp = f1_score(y, pred_grp, average="macro")

    print("=== 交差検証 ===")
    print(f"(A) 窓をランダムに分割     accuracy={acc_leak:.3f}  macro-F1={f1_leak:.3f}   <- 水増し")
    print(f"(B) 実験ごとに分割(Group)  accuracy={acc_grp:.3f}  macro-F1={f1_grp:.3f}   <- 正直な値")
    print(f"    差 = {acc_leak - acc_grp:+.3f}  (この差が漏えいの大きさ。当て推量は {max(dist.values())/len(y):.3f})\n")

    print("=== 正直な評価 (GroupKFold) の内訳 ===")
    print(classification_report(y, pred_grp, digits=3))
    print("混同行列 [行=正解, 列=予測]:", list(np.unique(y)))
    print(confusion_matrix(y, pred_grp), "\n")

    # LeaveOneGroupOut: 18 実験を 1 つずつ test にして、その実験の当たり方を見る
    print("=== 実験を 1 つずつ伏せたとき (LeaveOneGroupOut) ===")
    logo = LeaveOneGroupOut()
    per_exp = []
    for tr_idx, te_idx in logo.split(X, y, groups):
        no = int(groups[te_idx][0])
        clf.fit(X[tr_idx], y[tr_idx])
        acc = accuracy_score(y[te_idx], clf.predict(X[te_idx]))
        per_exp.append((no, y[te_idx][0], acc))
    per_exp.sort()
    for no, cond, acc in per_exp:
        bar = "#" * int(round(acc * 30))
        print(f"  実験{no:2d} ({cond:6s})  当たり={acc:.2f} |{bar}")
    accs = [a for _, _, a in per_exp]
    print(f"  -> 実験ごとの当たりは {min(accs):.2f}〜{max(accs):.2f} で大きく振れる。"
          f"平均 {np.mean(accs):.2f}\n")

    if plot:
        make_concept()
        make_plots(acc_leak, acc_grp, max(dist.values()) / len(y), per_exp)


def make_concept():
    """漏えいの概念図: 実験の窓がどちらの分け方でどう振り分けられるか。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    # 3 実験、それぞれ 4 窓。色 = どの実験から来た窓か
    exp_colors = ["#2e86ab", "#e07a1f", "#4c9a4c"]
    windows = [(e, k) for e in range(3) for k in range(4)]  # 12 窓

    # ランダム分割では窓がバラける。実験ごとでは実験 0,1 が train、2 が test。
    rand_side = [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1]  # 0=train, 1=test (色が両側に混ざる)
    grp_side = [0 if e < 2 else 1 for (e, k) in windows]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    cell = 0.9

    def draw(ax, sides, title, caption):
        train_x = test_x = 0
        for (e, k), side in zip(windows, sides):
            if side == 0:
                x, yrow = train_x, 1
                train_x += 1
            else:
                x, yrow = test_x, 0
                test_x += 1
            ax.add_patch(Rectangle((x, yrow), cell, cell, facecolor=exp_colors[e],
                                   edgecolor="white", lw=1.5))
        ax.text(-0.15, 1.45, "train", ha="right", va="center", fontsize=11, weight="bold")
        ax.text(-0.15, 0.45, "test", ha="right", va="center", fontsize=11, weight="bold")
        ax.set_xlim(-2.2, 8.5)
        ax.set_ylim(-0.6, 2.6)
        ax.set_title(title, fontsize=12)
        ax.text(3.0, -0.5, caption, ha="center", fontsize=9.5, color="#444")
        ax.axis("off")

    draw(axes[0], rand_side, "Random split (leaky)",
         "same experiment (color) appears on both sides")
    draw(axes[1], grp_side, "Group split (honest)",
         "each experiment stays wholly on one side")
    # 凡例
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=exp_colors[i], label=f"experiment {i+1}") for i in range(3)],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Windows from one experiment must not leak into both train and test", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig("leak_concept.png", dpi=130)
    print("saved leak_concept.png")


def make_plots(acc_leak, acc_grp, chance, per_exp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 図1: ランダム分割 vs 実験ごと分割
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    labels = ["Random split\n(leaky)", "Group split\n(honest)"]
    vals = [acc_leak, acc_grp]
    colors = ["#d1495b", "#2e86ab"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    ax.axhline(chance, ls="--", color="#888", lw=1.2)
    ax.text(1.45, chance + 0.01, f"chance = {chance:.2f}", color="#666", ha="right", fontsize=9)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=11)
    ax.annotate("", xy=(0, acc_leak), xytext=(0, acc_grp),
                arrowprops=dict(arrowstyle="<->", color="#333", lw=1.4))
    ax.text(0.08, (acc_leak + acc_grp) / 2, f"gap {acc_leak - acc_grp:+.3f}\n= leakage",
            va="center", fontsize=10)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("accuracy")
    ax.set_title("Same model, two ways of splitting the data")
    fig.tight_layout()
    fig.savefig("gap.png", dpi=130)
    print("saved gap.png")

    # 図2: 実験を1つずつ伏せたときの当たり方
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    nos = [f"{no}" for no, _, _ in per_exp]
    accs = [a for _, _, a in per_exp]
    cols = ["#d1495b" if c == "worn" else "#2e86ab" for _, c, _ in per_exp]
    ax.bar(nos, accs, color=cols)
    ax.axhline(0.5, ls="--", color="#888", lw=1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("held-out experiment")
    ax.set_ylabel("accuracy on that experiment")
    ax.set_title("Leave-one-experiment-out: the score swings wildly")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#d1495b", label="worn"),
                       Patch(color="#2e86ab", label="unworn")], loc="upper right")
    fig.tight_layout()
    fig.savefig("per_experiment.png", dpi=130)
    print("saved per_experiment.png")


if __name__ == "__main__":
    main()
