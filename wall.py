"""
wall.py — WallModel: 1D 非定常 HAM ソルバー
============================================

Künzel (1995) の2本の PDE を演算子分離 + Thomas 法で解く。

  Step A: 熱方程式 T を固定 → 水分方程式を Thomas 法で解く → φ_new
  Step B: φ_new を固定     → 熱方程式を Thomas 法で解く   → T_new

EnergyPlus HAMT との主な対応:
  ・Robin 境界条件 (対流熱・湿気抵抗)
  ・セル分割 (等比数列 r=1.5, 界面付近を細く)
  ・物性テーブルの線形補間
  ・δ = 2e-7 * T_K^0.81 / p_amb  (EnergyPlus 式)
  ・dH/dT = c·ρ + cw·w
  ・Lewis 則による湿気伝達係数

使い方:
  from wall import WallModel
  from materials import LAYERS, VB_INTERFACE

  wall = WallModel(LAYERS, VB_INTERFACE, hc_int=8.0, hc_ext=25.0)
  wall.warmup(phi_room=0.5, T_ext=7.2, phi_ext=0.9, dt=3600, n_hours=168)
  J = wall.step(phi_room=0.5, T_ext=7.2, phi_ext=0.9, dt=3600)
"""

from __future__ import annotations
import numpy as np
from materials import (
    LAYERS, VB_MU, VB_D, VB_INTERFACE,
    HV, P_AMBIENT, CP_AIR, RHO_AIR, LE, T_REF,
    w_of_phi, kw_of_w, mu_of_w, Dw_of_w, dHdT, dw_dphi,
    p_sat, delta_air, harmonic_mean,
)


class WallModel:
    """
    1D 多層壁体の非定常 HAM ソルバー。

    Parameters
    ----------
    layers       : LAYERS リスト (materials.py)
    vb_interface : 防湿シートを挟む layer ペア (indoor_idx, outdoor_idx)
    hc_int       : 室内表面対流熱伝達係数 [W/(m²·K)]
    hc_ext       : 室外表面対流熱伝達係数 [W/(m²·K)]
    """

    def __init__(
        self,
        layers       : list[dict]  = LAYERS,
        vb_interface : tuple[int,int] = VB_INTERFACE,
        hc_int       : float = 8.0,
        hc_ext       : float = 25.0,
    ) -> None:
        self._layers = layers
        self._vb_int = vb_interface

        # ── 表面対流係数 ──────────────────────────────
        self._hc_int = hc_int
        self._hc_ext = hc_ext
        self._hm_int = hc_int / (CP_AIR * LE ** (2/3) * RHO_AIR * P_AMBIENT)
        self._hm_ext = hc_ext / (CP_AIR * LE ** (2/3) * RHO_AIR * P_AMBIENT)
        self._Rh_int = 1.0 / hc_int
        self._Rh_ext = 1.0 / hc_ext
        self._Rv_int = 1.0 / self._hm_int   # [sPa/kg]
        self._Rv_ext = 1.0 / self._hm_ext

        # ── セル生成 ──────────────────────────────────
        self._widths, self._centers, self._cmat, self._lranges = \
            self._build_cells()
        self.N = len(self._widths)
        self._A = 1.0   # 単位面積 [m²]

        # 防湿シート界面のセルインデックス
        vb_l_layer, vb_r_layer = vb_interface
        self._vb_L = self._lranges[vb_l_layer][1] - 1   # indoor側最後セル
        self._vb_R = self._lranges[vb_r_layer][0]        # outdoor側最初セル

        # ── 状態変数 (初期値は warmup または手動セット) ──
        self._phi = np.full(self.N, 0.5)
        self._T   = np.full(self.N, 20.0)

        self._print_info()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Public properties
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @property
    def phi(self) -> np.ndarray:
        """壁体内相対湿度プロファイル φ [-]  (コピーを返す)"""
        return self._phi.copy()

    @property
    def T(self) -> np.ndarray:
        """壁体内温度プロファイル T [°C]  (コピーを返す)"""
        return self._T.copy()

    @property
    def phi_vbL(self) -> float:
        """防湿シート室内側 φ [-]"""
        return float(self._phi[self._vb_L])

    @property
    def phi_vbR(self) -> float:
        """防湿シート室外側 φ [-]"""
        return float(self._phi[self._vb_R])

    @property
    def centers(self) -> np.ndarray:
        """セル中心位置 [m]"""
        return self._centers.copy()

    @property
    def widths(self) -> np.ndarray:
        """セル幅 [m]"""
        return self._widths.copy()

    @property
    def cell_materials(self) -> np.ndarray:
        """各セルが属する layer インデックス"""
        return self._cmat.copy()

    @property
    def hm_int(self) -> float:
        """室内表面湿気伝達係数 [kg/(m²·s·Pa)]"""
        return self._hm_int

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Public methods
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def initialize(self, phi_room: float, T_in: float,
                   T_ext: float, phi_ext: float) -> None:
        """壁体の初期温度・湿度プロファイルを線形補間で設定する。"""
        self._phi = np.linspace(phi_room, phi_ext, self.N)
        self._T   = np.linspace(T_in,    T_ext,   self.N)

    def warmup(
        self,
        phi_room: float,
        T_ext   : float,
        phi_ext : float,
        dt      : float = 3600.0,
        n_hours : int   = 168,
    ) -> None:
        """
        Warm-up: 一定気象条件で n_hours 時間回し、壁体を準定常に収束させる。
        EnergyPlus の warm-up days に相当。

        Parameters
        ----------
        phi_room : 室内相対湿度 (固定値) [-]
        T_ext    : 室外温度 [°C]
        phi_ext  : 室外相対湿度 [-]
        dt       : タイムステップ [s]
        n_hours  : warm-up 時間数
        """
        print(f"Warm-up ({n_hours} h, phi_room={phi_room:.3f} 固定)...")
        for _ in range(n_hours):
            self._step_once(phi_room, T_ext, phi_ext, dt)
        print(f"  完了: T_surf={self._T[0]:.2f}°C  "
              f"phi_surf={self._phi[0]:.4f}  "
              f"phi_vbL={self.phi_vbL:.4f}  phi_vbR={self.phi_vbR:.4f}")

    def step(
        self,
        phi_room: float,
        T_ext   : float,
        phi_ext : float,
        dt      : float = 3600.0,
    ) -> float:
        """
        1 タイムステップを解いて壁面フラックスを返す。

        Parameters
        ----------
        phi_room : 室内相対湿度 [-]  (RoomModel から受け取る連成変数)
        T_ext    : 室外温度 [°C]
        phi_ext  : 室外相対湿度 [-]
        dt       : タイムステップ [s]

        Returns
        -------
        J_wall : 室内→壁への水分フラックス [kg/(m²·s)]
                 正 = 壁が吸湿, 負 = 壁が放湿
        """
        self._step_once(phi_room, T_ext, phi_ext, dt)
        T_in  = 20.0   # ← RoomModel.T_in と同期させる場合は引数で渡す
        ps_in = p_sat(T_in)
        pv_room = phi_room * ps_in
        pv_surf = self._phi[0] * p_sat(self._T[0])
        return self._hm_int * (pv_room - pv_surf)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Private: セル生成
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _build_cells(self):
        widths = []; centers = []; cmat = []; lranges = []
        xoff = 0.0
        for m, layer in enumerate(self._layers):
            ws, cs = self._make_cells_for_layer(layer)
            s = len(widths)
            widths.extend(ws.tolist())
            centers.extend((cs + xoff).tolist())
            cmat.extend([m] * len(ws))
            lranges.append((s, len(widths)))
            xoff += layer["thickness"]
        return (np.array(widths), np.array(centers),
                np.array(cmat, dtype=int), lranges)

    @staticmethod
    def _make_cells_for_layer(layer: dict):
        L, Nc = layer["thickness"], layer["n_cells"]
        if Nc == 1:
            return np.array([L]), np.array([L / 2])
        half = Nc // 2; r = 1.5
        w0 = L / 2 / sum(r ** k for k in range(half + Nc % 2))
        hw = np.array([w0 * r ** k for k in range(half)])
        ws = (np.concatenate([hw, hw[::-1]]) if Nc % 2 == 0
              else np.concatenate([hw, [w0 * r ** half], hw[::-1]]))
        fc = np.concatenate([[0.0], np.cumsum(ws)])
        return ws, 0.5 * (fc[:-1] + fc[1:])

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Private: 1ステップ (演算子分離 + Thomas)
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _step_once(self, phi_room, T_ext, phi_ext, dt):
        phi, T = self._phi, self._T
        N, A   = self.N, self._A
        wids   = self._widths
        cmat   = self._cmat
        lrs    = self._layers
        vb_L, vb_R = self._vb_L, self._vb_R

        ps_e  = p_sat(T_ext);  pv_e  = phi_ext  * ps_e
        T_in  = 20.0   # 室内温度 (固定)
        ps_in = p_sat(T_in);   pv_in = phi_room * ps_in

        # 防湿シートの追加蒸気抵抗 (温度依存)
        T_vb  = 0.5 * (T[vb_L] + T[vb_R])
        Rv_vb = VB_MU * VB_D / (delta_air(T_vb) * A)

        # ── Step A: 水分方程式 ────────────────────────
        aw = np.zeros(N); bw = np.zeros(N)
        cw = np.zeros(N); dw = np.zeros(N)

        for i in range(N):
            layer = lrs[cmat[i]]
            w_i   = w_of_phi(layer, phi[i])
            dw_i  = dw_dphi(layer, phi[i])
            ps_i  = p_sat(T[i])
            del_i = delta_air(T[i])
            mu_i  = mu_of_w(layer, w_i)
            Dw_i  = Dw_of_w(layer, w_i)
            Cw_i  = dw_i * wids[i] * A

            bw[i] = Cw_i / dt
            dw[i] = Cw_i / dt * phi[i]

            if i == 0:           # 室内面
                bw[i] += ps_i / self._Rv_int
                dw[i] += phi_room * ps_in / self._Rv_int
            elif i == N - 1:     # 室外面
                bw[i] += ps_i / self._Rv_ext
                dw[i] += phi_ext * ps_e / self._Rv_ext

            for j in ([i-1] if i > 0 else []) + ([i+1] if i < N-1 else []):
                l_j  = lrs[cmat[j]]
                w_j  = w_of_phi(l_j, phi[j])
                dw_j = dw_dphi(l_j, phi[j])
                ps_j = p_sat(T[j])
                del_j= delta_air(T[j])
                mu_j = mu_of_w(l_j, w_j)
                Dw_j = Dw_of_w(l_j, w_j)
                x_ij = 0.5 * (wids[i] + wids[j])

                mu_ij  = harmonic_mean(mu_i,  mu_j)
                del_ij = harmonic_mean(del_i, del_j)
                Dw_ij  = harmonic_mean(Dw_i,  Dw_j)
                dw_ij  = harmonic_mean(dw_i,  dw_j)
                Rv_ij  = mu_ij * x_ij / (del_ij * A)
                eff    = Dw_ij * dw_ij
                Rw_ij  = x_ij / (eff * A) if eff > 1e-20 else 1e30

                # 防湿シート界面
                if (i == vb_L and j == vb_R) or (i == vb_R and j == vb_L):
                    Rv_ij += Rv_vb
                    Rw_ij  = 1e30

                inv_Rw = 1.0 / Rw_ij
                inv_Rv = 1.0 / Rv_ij
                bw[i] += inv_Rw + ps_i * inv_Rv
                if j == i - 1:
                    aw[i] = -(inv_Rw + ps_j * inv_Rv)
                else:
                    cw[i] = -(inv_Rw + ps_j * inv_Rv)

        phi_new = np.clip(self._thomas(aw, bw, cw, dw), 0.01, 0.999)

        # ── Step B: 熱方程式 ──────────────────────────
        ah = np.zeros(N); bh = np.zeros(N)
        ch = np.zeros(N); dh = np.zeros(N)

        for i in range(N):
            layer = lrs[cmat[i]]
            w_i   = w_of_phi(layer, phi_new[i])
            kw_i  = kw_of_w(layer, w_i)
            ps_i  = p_sat(T[i])
            pv_i  = phi_new[i] * ps_i
            del_i = delta_air(T[i])
            mu_i  = mu_of_w(layer, w_i)
            Chi_i = dHdT(layer, w_i) * wids[i] * A

            bh[i] = Chi_i / dt
            dh[i] = Chi_i / dt * T[i]

            if i == 0:
                bh[i] += 1.0 / self._Rh_int
                dh[i] += T_in / self._Rh_int
                dh[i] += HV * (pv_in - pv_i) / self._Rv_int   # 蒸発熱 (陽的)
            elif i == N - 1:
                bh[i] += 1.0 / self._Rh_ext
                dh[i] += T_ext / self._Rh_ext
                dh[i] += HV * (pv_e - pv_i) / self._Rv_ext

            for j in ([i-1] if i > 0 else []) + ([i+1] if i < N-1 else []):
                l_j  = lrs[cmat[j]]
                w_j  = w_of_phi(l_j, phi_new[j])
                kw_j = kw_of_w(l_j, w_j)
                ps_j = p_sat(T[j])
                pv_j = phi_new[j] * ps_j
                del_j= delta_air(T[j])
                mu_j = mu_of_w(l_j, w_j)
                x_ij = 0.5 * (wids[i] + wids[j])

                k_ij   = harmonic_mean(kw_i, kw_j)
                mu_ij  = harmonic_mean(mu_i, mu_j)
                del_ij = harmonic_mean(del_i, del_j)
                Rh_ij  = x_ij / (k_ij  * A)
                Rv_ij  = mu_ij * x_ij / (del_ij * A)

                if (i == vb_L and j == vb_R) or (i == vb_R and j == vb_L):
                    Rv_ij += Rv_vb

                bh[i] += 1.0 / Rh_ij
                dh[i] += HV * (pv_j - pv_i) / Rv_ij   # 蒸発熱 (陽的)
                if j == i - 1:
                    ah[i] = -1.0 / Rh_ij
                else:
                    ch[i] = -1.0 / Rh_ij

        T_new = self._thomas(ah, bh, ch, dh)

        self._phi = phi_new
        self._T   = T_new

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Private: Thomas アルゴリズム
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @staticmethod
    def _thomas(a, b, c, d) -> np.ndarray:
        """三対角行列 Ax=d を解く (a:下対角, b:主対角, c:上対角)"""
        n  = len(d)
        c_ = c.copy().astype(float)
        d_ = d.copy().astype(float)
        x  = np.zeros(n)
        c_[0] /= b[0]; d_[0] /= b[0]
        for i in range(1, n):
            denom  = b[i] - a[i] * c_[i-1]
            c_[i]  = c[i] / denom if i < n - 1 else 0.0
            d_[i]  = (d[i] - a[i] * d_[i-1]) / denom
        x[-1] = d_[-1]
        for i in range(n - 2, -1, -1):
            x[i] = d_[i] - c_[i] * x[i+1]
        return x

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Private: 初期化メッセージ
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _print_info(self) -> None:
        vb_l, vb_r = self._vb_int
        sd = VB_MU * VB_D
        print("壁体セル構成 (室内→室外):")
        for m, (s, e) in enumerate(self._lranges):
            print(f"  {self._layers[m]['name']:8s}: "
                  f"cells {s:2d}–{e-1:2d}  "
                  f"{self._layers[m]['thickness']*1000:6.1f} mm")
        print(f"  防湿シート: cells {self._vb_L}–{self._vb_R} の界面 "
              f"({self._layers[vb_l]['name']}/{self._layers[vb_r]['name']}間) "
              f"Sd={sd:.0f}m")
        print(f"  総セル数: {self.N}")
