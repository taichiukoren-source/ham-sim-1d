"""
weather.py — 気象データ読み込み
================================

WeatherData:
  .T    : 外気温 [°C]  shape (n,)
  .phi  : 外気相対湿度 [-]  shape (n,)
  .n    : ステップ数

使い方:
  from weather import load_epw, make_sample
  wea = load_epw('path/to/file.epw', start=0, n=168)
  wea = make_sample('tsukuba_jan')
"""

import csv
import numpy as np
from dataclasses import dataclass


@dataclass
class WeatherData:
    T  : np.ndarray   # 外気温 [°C]
    phi: np.ndarray   # 外気相対湿度 [-]

    @property
    def n(self) -> int:
        return len(self.T)

    def __iter__(self):
        """for Te, phi_e in weather: ... の形で使えるようにする"""
        return zip(self.T, self.phi)

    def __repr__(self) -> str:
        return (f"WeatherData(n={self.n}, "
                f"T={self.T.min():.1f}~{self.T.max():.1f}°C, "
                f"phi={self.phi.min():.2f}~{self.phi.max():.2f})")


def load_epw(path: str, start: int = 0, n: int = 168) -> WeatherData:
    """
    EnergyPlus Weather (EPW) ファイルを読み込む。

    Parameters
    ----------
    path  : EPW ファイルのパス
    start : 開始行オフセット (0 = 1月1日0時)
    n     : 読み込む時間数

    Returns
    -------
    WeatherData
    """
    rows: list[list[str]] = []
    with open(path, newline='', encoding='utf-8') as f:
        for i, row in enumerate(csv.reader(f)):
            if i >= 8:           # ヘッダ8行をスキップ
                rows.append(row)

    rows = rows[start: start + n]
    T   = np.array([float(r[6]) for r in rows])
    phi = np.clip(np.array([float(r[8]) for r in rows]) / 100.0, 0.01, 0.999)
    return WeatherData(T=T, phi=phi)


def make_sample(location: str = 'tsukuba_jan') -> WeatherData:
    """
    内蔵サンプル気象データを返す。

    location: 'tsukuba_jan' (つくば市 1月第1週, 168h)
    """
    if location == 'tsukuba_jan':
        n = 168
        daily_mean = np.array([-1.5, -0.8,  0.2,  1.0, -0.5, -2.0, -1.0])
        daily_amp  = np.array([ 6.5,  7.0,  7.5,  8.0,  7.0,  6.0,  6.5])
        T = np.array([
            daily_mean[s // 24]
            + daily_amp[s // 24] * np.sin(2 * np.pi * (s % 24 - 14) / 24)
            for s in range(n)
        ])
        phi = np.clip(0.78 - 0.018 * (T - daily_mean.mean()), 0.45, 0.92)
        return WeatherData(T=T, phi=phi)
    else:
        raise ValueError(f"Unknown location: {location!r}")


def interpolate(wea: WeatherData, dt_min: int) -> WeatherData:
    """
    1時間刻みの気象データを dt_min 分刻みに線形補間する。

    EPW は毎時正時の値なので、1分刻みには時刻間を補間する。
    最終時刻は先頭と連続するよう折り返す (年間ループ対応)。

    Parameters
    ----------
    wea    : 1時間刻みの WeatherData
    dt_min : 補間後のタイムステップ [分]  (例: 1)

    Returns
    -------
    WeatherData  (n * 60/dt_min ステップ)
    """
    steps_per_hour = 60 // dt_min
    n_hours = wea.n

    # 折り返し用に先頭を末尾に追加
    T_ext   = np.append(wea.T,   wea.T[0])
    phi_ext = np.append(wea.phi, wea.phi[0])

    t_orig = np.arange(n_hours + 1)                         # [0, 1, ..., n]
    t_new  = np.arange(n_hours * steps_per_hour) / steps_per_hour  # [0, 1/k, 2/k, ...]

    T_interp   = np.interp(t_new, t_orig, T_ext)
    phi_interp = np.clip(np.interp(t_new, t_orig, phi_ext), 0.01, 0.999)

    return WeatherData(T=T_interp, phi=phi_interp)
