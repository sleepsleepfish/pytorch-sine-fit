# PyTorchによる正弦関数の近似

PyTorch公式チュートリアル「PyTorch: Tensors」の改変版です。区間 `[-π, π]` 上で
`sin(x)` を三次多項式で近似します。元の教材と同じく、二乗誤差の総和を損失とし、
勾配を手計算して係数を更新します。

## 実行方法

Python 3.12 と uv を使用します。PyTorchのCPU版は uv が取得します。

```sh
uv sync --locked
uv run --locked python sine_fit.py
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

## 変更内容

- 多項式の各項を特徴量行列にまとめ、行列演算で予測値と勾配を求めます。
- 学習処理を型ヒント付きの関数に分け、係数と学習前後の損失を返します。
- 局所乱数ジェネレーターにシードを設定し、同じ環境で初期値を再現できます。
- 特徴量の順序、損失の低下と近似精度、シードによる再現性をpytestで検証します。

## 出典

- [PyTorch: Tensors](https://docs.pytorch.org/tutorials/beginner/examples_tensor/polynomial_tensor.html)
- [元のソースコード](https://github.com/pytorch/tutorials/blob/main/beginner_source/examples_tensor/polynomial_tensor.py)
- 元コードのライセンスと著作権表示は [LICENSE](LICENSE) に掲載しています。
