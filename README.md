# 地球科学のためのFEM入門：サンプルコード

note の連載「[地球科学のためのFEM入門](https://note.com/geofemlab/m/mf41dae28fd42)」（GeoFEM Lab）で無料公開している Python コードです。各記事の「全体のコード」の節に載せたものと同じ内容です。

式の導出とコードの説明は、記事で読めます。

## コードと記事の対応

| 回 | コード | 内容 | 記事 |
|---|---|---|---|
| 第10回 | [fem1d.py](article10/fem1d.py) | NumPy だけで書く1次元 FEM | [前編](https://note.com/geofemlab/n/n759811005089)・[後編](https://note.com/geofemlab/n/ncb413430d371) |
| 第11回 | [fem1d_sparse.py](article11/fem1d_sparse.py) | 疎行列での組み立てと、誤差の収束 | [前編](https://note.com/geofemlab/n/nc4903c6c01d8)・[後編](https://note.com/geofemlab/n/n943981b59a46) |
| 第12回 | [fem1d_heat.py](article12/fem1d_heat.py) | 地殻の温度と地表の熱流量 | [記事](https://note.com/geofemlab/n/nc71d445b0c00) |
| 第13回 | [fem1d_layers.py](article13/fem1d_layers.py) | 物性の異なる2層の地殻 | [記事](https://note.com/geofemlab/n/n7215139364f9) |
| 第14回 | [fem1d_advection.py](article14/fem1d_advection.py) | 地下水の流れと地温（移流拡散） | [記事](https://note.com/geofemlab/n/n04ffa1751989) |
| 第15回 | [fem1d_heat_time.py](article15/fem1d_heat_time.py) | 地温の季節変化（非定常熱伝導） | [前編](https://note.com/geofemlab/n/n905922ae0f2d)・[後編](https://note.com/geofemlab/n/n7bbdec47196c) |
| 第16回 前編 | [fem1d_picard.py](article16/fem1d_picard.py) | 温度で変わる熱伝導率（ピカール反復） | [前編](https://note.com/geofemlab/n/n5046ac24b397) |
| 第16回 後編 | [fem1d_nonlinear.py](article16/fem1d_nonlinear.py) | 同じ問題をニュートン法で解く | [後編](https://note.com/geofemlab/n/nd05c952d5d87) |
| 第17回 | [fem1d_flexure.py](article17/fem1d_flexure.py) | 火山の重みによるプレートのたわみ（エルミート要素） | [前編](https://note.com/geofemlab/n/n0e5d3e42b84a)・[後編](https://note.com/geofemlab/n/n162bc2772bfb) |
| 第18回 | [fem1d_consolidation.py](article18/fem1d_consolidation.py) | 粘土の圧密による地盤沈下（後退オイラー法とクランク・ニコルソン法） | [前編](https://note.com/geofemlab/n/n30247d89e5a8)・[後編](https://note.com/geofemlab/n/n300af9847e7a) |
| 第19回 | [fem1d_sh_wave.py](article19/fem1d_sh_wave.py) | やわらかい地盤の地震の揺れ（S波の波動方程式と粘性境界） | [前編](https://note.com/geofemlab/n/n9f7caa0fef0e)・[後編](https://note.com/geofemlab/n/n8e5c0ae1b888) |
| 第20回 | [fem2d_element.py](article20/fem2d_element.py) | 2次元の四角形要素1個の行列（定常熱伝導） | [記事](https://note.com/geofemlab/n/n092c68c17976) |

## 動かし方

Python 3.12 以上と、NumPy・SciPy・Matplotlib が必要です。`requirements.txt` には、動作を確認したバージョンを指定しています（Python 3.12 と 3.15 で確認）。

```
pip install -r requirements.txt
python article10/fem1d.py
```

どのファイルも単独で動き、記事に載せたおもな数値を表示します。`fem1d.py` は、実行したフォルダに図 `fem1d_result.png` も保存します。

## ライセンス

このリポジトリのコードは [MIT License](LICENSE) で公開しています。note の記事の本文と図は対象外です。
