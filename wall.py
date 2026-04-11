"""
wall.py — WallModel: 1D 非定常 HAM ソルバー (NumPy ベクトル化版)
=================================================================

Künzel (1995) の2本の PDE を演算子分離 + Thomas 法で解く。

  Step A: T 固定 → 水分方程式を Thomas 法 → φ_new
  Step B: φ_new 固定 → 熱方程式を Thomas 法 → T_new

_step_once はセルループを排除して完全にベクトル化済み。
年間 dt=60s (525,600ステップ) を現実的な時間で計算できる。
"""

from __future__ import annotations
import numpy as np
from materials import (
    LAYERS, VB_MU, VB_D, VB_INTERFACE,
    HV, P_AMBIENT, CP_AIR, RHO_AIR, LE, T_REF,
    p_sat, delta_air,
)


# ──────────────────────────────────────────────────────
# モジュールレベルで物性テーブルを ndarray にキャッシュ
# ──────────────────────────────────────────────────────
_SORP_X  = [np.asarray(L["sorption"][:, 0])      for L in LAYERS]
_SORP_Y  = [np.asarray(L["sorption"][:, 1])      for L in LAYERS]
_COND_X  = [np.asarray(L["conductivity"][:, 0])  for L in LAYERS]
_COND_Y  = [np.asarray(L["conductivity"][:, 1])  for L in LAYERS]
_MU_X    = [np.asarray(L["mu"][:, 0])            for L in LAYERS]
_MU_Y    = [np.asarray(L["mu"][:, 1])            for L in LAYERS]
_DW_X    = [np.asarray(L["Dw"][:, 0])            for L in LAYERS]
_DW_Y    = [np.asarray(L["Dw"][:, 1])            for L in LAYERS]
_RHO_C   = np.array([L["rho"] * L["c"] for L in LAYERS])  # ρc [J/(m³K)]
_CW      = 4180.0   # 水の比熱 [J/(kg·K)]
_HV      = HV


def _vec_interp(x_arr: np.ndarray, cmat: np.ndarray,
                x_tables, y_tables) -> np.ndarray:
    """各セルの material に応じたテーブル補間をベクトル化する。"""
    out = np.empty(len(x_arr))
    for m, (xt, yt) in enumerate(zip(x_tables, y_tables)):
        mask = cmat == m
        if mask.any():
            out[mask] = np.interp(x_arr[mask], xt, yt)
    return out


def _p_sat_vec(T: np.ndarray) -> np.ndarray:
    """飽和水蒸気圧 [Pa] のベクトル版"""
    Tc = np.clip(T, -50.0, 100.0)
    return 610.5 * np.exp(17.269 * Tc / (237.3 + Tc))


def _delta_air_vec(T: np.ndarray) -> np.ndarray:
    """空気中の水蒸気拡散係数 δ [kg/(m·s·Pa)] のベクトル版 (EnergyPlus式)"""
    return 2e-7 * np.maximum(T + T_REF, 1.0) ** 0.81 / P_AMBIENT


def _harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * a * b / (a + b + 1e-30)


def _thomas(a: np.ndarray, b: np.ndarray,
            c: np.ndarray, d: np.ndarray) -> np.ndarray:
    """三対角行列 Ax=d を解く (a:下対角, b:主対角, c:上対角)"""
    n = len(d)
    c_ = c.copy(); d_ = d.copy(); x = np.empty(n)
    c_[0] /= b[0]; d_[0] /= b[0]
    for i in range(1, n):
        denom  = b[i] - a[i] * c_[i - 1]
        c_[i]  = c[i] / denom if i < n - 1 else 0.0
        d_[i]  = (d[i] - a[i] * d_[i - 1]) / denom
    x[-1] = d_[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_[i] - c_[i] * x[i + 1]
    return x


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
        layers       : list[dict]     = LAYERS,
        vb_interface : tuple[int, int] = VB_INTERFACE,
        hc_int       : float = 8.0,
        hc_ext       : float = 25.0,
    ) -> None:
        self._layers = layers
        self._vb_int = vb_interface

        self._hc_int = hc_int
        self._hc_ext = hc_ext
        self._hm_int = hc_int / (CP_AIR * LE ** (2/3) * RHO_AIR * P_AMBIENT)
        self._hm_ext = hc_ext / (CP_AIR * LE ** (2/3) * RHO_AIR * P_AMBIENT)
        self._Rh_int = 1.0 / hc_int
        self._Rh_ext = 1.0 / hc_ext
        self._Rv_int = 1.0 / self._hm_int
        self._Rv_ext = 1.0 / self._hm_ext

        self._widths, self._centers, self._cmat, self._lranges = \
            self._build_cells()
        self.N   = len(self._widths)
        self._A  = 1.0

        vb_l, vb_r = vb_interface
        self._vb_L = self._lranges[vb_l][1] - 1
        self._vb_R = self._lranges[vb_r][0]

        # セルペアのインデックスを事前計算 (ベクトル化用)
        self._i_arr = np.arange(self.N)
        self._left  = np.arange(-1, self.N - 1)   # i-1 (-1は無効)
        self._right = np.arange(1,  self.N + 1)   # i+1 (N は無効)

        self._phi = np.full(self.N, 0.5)
        self._T   = np.full(self.N, 20.0)

        self._print_info()

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Properties
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @property
    def phi(self) -> np.ndarray:
        return self._phi.copy()

    @property
    def T(self) -> np.ndarray:
        return self._T.copy()

    @property
    def phi_vbL(self) -> float:
        return float(self._phi[self._vb_L])

    @property
    def phi_vbR(self) -> float:
        return float(self._phi[self._vb_R])

    @property
    def centers(self) -> np.ndarray:
        return self._centers.copy()

    @property
    def widths(self) -> np.ndarray:
        return self._widths.copy()

    @property
    def cell_materials(self) -> np.ndarray:
        return self._cmat.copy()

    @property
    def hm_int(self) -> float:
        return self._hm_int

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Public methods
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def initialize(self, phi_room: float, T_in: float,
                   T_ext: float, phi_ext: float) -> None:
        self._phi = np.linspace(phi_room, phi_ext, self.N)
        self._T   = np.linspace(T_in, T_ext, self.N)

    def warmup(self, phi_room: float, T_ext: float, phi_ext: float,
               dt: float = 3600.0, n_hours: int = 168) -> None:
        print(f"Warm-up ({n_hours} h, phi_room={phi_room:.3f} 固定)...")
        for _ in range(n_hours):
            self._step_once(phi_room, T_ext, phi_ext, dt)
        print(f"  完了: T_surf={self._T[0]:.2f}°C  "
              f"phi_surf={self._phi[0]:.4f}  "
              f"phi_vbL={self.phi_vbL:.4f}  phi_vbR={self.phi_vbR:.4f}")

    def step(self, phi_room: float, T_ext: float,
             phi_ext: float, dt: float = 3600.0) -> float:
        """
        1ステップ解いて壁面フラックス J_wall [kg/(m²·s)] を返す。
        正 = 室内→壁 (吸湿), 負 = 壁→室内 (放湿)
        """
        self._step_once(phi_room, T_ext, phi_ext, dt)
        T_in    = 20.0
        pv_room = phi_room * _p_sat_vec(np.array([T_in]))[0]
        pv_surf = self._phi[0] * _p_sat_vec(np.array([self._T[0]]))[0]
        return self._hm_int * (pv_room - pv_surf)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Vectorized _step_once
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _step_once(self, phi_room: float, T_ext: float,
                   phi_ext: float, dt: float) -> None:
        phi  = self._phi
        T    = self._T
        N    = self.N
        wids = self._widths
        cmat = self._cmat
        A    = self._A
        vb_L = self._vb_L
        vb_R = self._vb_R

        T_in  = 20.0
        ps_e  = _p_sat_vec(np.array([T_ext]))[0]
        pv_e  = phi_ext * ps_e
        ps_in = _p_sat_vec(np.array([T_in]))[0]
        pv_in = phi_room * ps_in

        # 防湿シート蒸気抵抗
        T_vb  = 0.5 * (T[vb_L] + T[vb_R])
        Rv_vb = VB_MU * VB_D / (_delta_air_vec(np.array([T_vb]))[0] * A)

        # ── セル物性 (ベクトル化) ──────────────────
        phi_c = np.clip(phi, 0.0, 1.0)
        w     = _vec_interp(phi_c,  cmat, _SORP_X,  _SORP_Y)
        kw    = _vec_interp(w,      cmat, _COND_X,  _COND_Y)
        mu    = np.maximum(_vec_interp(w, cmat, _MU_X, _MU_Y), 1.0)
        Dw    = np.maximum(_vec_interp(w, cmat, _DW_X, _DW_Y), 0.0)
        ps    = _p_sat_vec(T)
        delta = _delta_air_vec(T)

        # ∂w/∂φ (中心差分, ベクトル化)
        h      = 1e-5
        phi_h  = np.clip(phi, h, 1.0 - h)
        dw_p   = _vec_interp(phi_h + h, cmat, _SORP_X, _SORP_Y)
        dw_m   = _vec_interp(phi_h - h, cmat, _SORP_X, _SORP_Y)
        dw_dph = np.maximum((dw_p - dw_m) / (2 * h), 1e-6)

        # 有効熱容量 Chi [J/(m³K)]
        rho_c  = np.array([_RHO_C[cmat[i]] for i in range(N)])
        Chi    = (rho_c + _CW * w) * wids * A
        Cw     = dw_dph * wids * A

        # ── 界面物性 (左右ペア) ────────────────────
        # L[i] = セル i と i-1 の界面  (i=0 は境界なのでダミー)
        # R[i] = セル i と i+1 の界面  (i=N-1 は境界なのでダミー)

        # 左界面 (i と i-1)
        w_l    = np.roll(w,    1)
        kw_l   = np.roll(kw,   1)
        mu_l   = np.roll(mu,   1)
        delta_l= np.roll(delta,1)
        Dw_l   = np.roll(Dw,   1)
        dw_l   = np.roll(dw_dph,1)
        ps_l   = np.roll(ps,   1)
        x_l    = 0.5 * (wids + np.roll(wids, 1))

        mu_l_h  = _harmonic(mu,    mu_l)
        del_l_h = _harmonic(delta, delta_l)
        Dw_l_h  = _harmonic(Dw,    Dw_l)
        dw_l_h  = _harmonic(dw_dph,dw_l)
        Rv_l    = mu_l_h * x_l / (del_l_h * A)
        eff_l   = Dw_l_h * dw_l_h
        Rw_l    = np.where(eff_l > 1e-20, x_l / (eff_l * A), 1e30)

        # 右界面 (i と i+1)
        w_r    = np.roll(w,    -1)
        kw_r   = np.roll(kw,   -1)
        mu_r   = np.roll(mu,   -1)
        delta_r= np.roll(delta,-1)
        Dw_r   = np.roll(Dw,   -1)
        dw_r   = np.roll(dw_dph,-1)
        ps_r   = np.roll(ps,   -1)
        x_r    = 0.5 * (wids + np.roll(wids,-1))

        mu_r_h  = _harmonic(mu,    mu_r)
        del_r_h = _harmonic(delta, delta_r)
        Dw_r_h  = _harmonic(Dw,    Dw_r)
        dw_r_h  = _harmonic(dw_dph,dw_r)
        Rv_r    = mu_r_h * x_r / (del_r_h * A)
        eff_r   = Dw_r_h * dw_r_h
        Rw_r    = np.where(eff_r > 1e-20, x_r / (eff_r * A), 1e30)

        # 防湿シート追加
        Rv_l[vb_R] += Rv_vb;  Rw_l[vb_R] = 1e30
        Rv_r[vb_L] += Rv_vb;  Rw_r[vb_L] = 1e30

        inv_Rw_l = 1.0 / Rw_l;  inv_Rv_l = 1.0 / Rv_l
        inv_Rw_r = 1.0 / Rw_r;  inv_Rv_r = 1.0 / Rv_r

        # ── Step A: 水分方程式 ────────────────────
        bw = Cw / dt
        dw_ = Cw / dt * phi
        aw = np.zeros(N)
        cw_ = np.zeros(N)

        # 内部セル: 左右隣との接続
        has_l = self._i_arr > 0
        has_r = self._i_arr < N - 1

        bw[has_l] += inv_Rw_l[has_l] + ps[has_l] * inv_Rv_l[has_l]
        aw[has_l]  = -(inv_Rw_l[has_l] + ps_l[has_l] * inv_Rv_l[has_l])
        bw[has_r] += inv_Rw_r[has_r] + ps[has_r] * inv_Rv_r[has_r]
        cw_[has_r] = -(inv_Rw_r[has_r] + ps_r[has_r] * inv_Rv_r[has_r])

        # 境界
        bw[0]   += ps[0]   / self._Rv_int;   dw_[0]   += phi_room * ps_in / self._Rv_int
        bw[N-1] += ps[N-1] / self._Rv_ext;   dw_[N-1] += phi_ext  * ps_e  / self._Rv_ext
        aw[0]   = 0.0

        phi_new = np.clip(_thomas(aw, bw, cw_, dw_), 0.01, 0.999)

        # ── Step B: 熱方程式 (phi_new を使用) ────
        # 更新後の物性
        w2   = _vec_interp(np.clip(phi_new, 0, 1), cmat, _SORP_X, _SORP_Y)
        kw2  = _vec_interp(w2, cmat, _COND_X, _COND_Y)
        mu2  = np.maximum(_vec_interp(w2, cmat, _MU_X, _MU_Y), 1.0)
        pv2  = phi_new * ps   # pv = phi*ps(T_old) (陽的)

        kw2_l  = np.roll(kw2, 1);  mu2_l = np.roll(mu2, 1)
        kw2_r  = np.roll(kw2,-1);  mu2_r = np.roll(mu2,-1)
        pv2_l  = np.roll(pv2, 1);  pv2_r = np.roll(pv2,-1)

        k_l_h   = _harmonic(kw2, kw2_l);   k_r_h  = _harmonic(kw2, kw2_r)
        mu2_l_h = _harmonic(mu2, mu2_l);   mu2_r_h= _harmonic(mu2, mu2_r)
        Rh_l    = x_l / (k_l_h  * A);     Rh_r   = x_r / (k_r_h  * A)
        Rv2_l   = mu2_l_h * x_l / (del_l_h * A)
        Rv2_r   = mu2_r_h * x_r / (del_r_h * A)

        Rv2_l[vb_R] += Rv_vb
        Rv2_r[vb_L] += Rv_vb

        rho_c2 = np.array([_RHO_C[cmat[i]] for i in range(N)])
        Chi2   = (rho_c2 + _CW * w2) * wids * A

        bh  = Chi2 / dt
        dh_ = Chi2 / dt * T
        ah  = np.zeros(N)
        ch  = np.zeros(N)

        bh[has_l] += 1.0 / Rh_l[has_l]
        ah[has_l]  = -1.0 / Rh_l[has_l]
        dh_[has_l]+= _HV * (pv2_l[has_l] - pv2[has_l]) / Rv2_l[has_l]

        bh[has_r] += 1.0 / Rh_r[has_r]
        ch[has_r]  = -1.0 / Rh_r[has_r]
        dh_[has_r]+= _HV * (pv2_r[has_r] - pv2[has_r]) / Rv2_r[has_r]

        # 境界
        bh[0]   += 1.0 / self._Rh_int
        dh_[0]  += T_in  / self._Rh_int + _HV * (pv_in - pv2[0])   / self._Rv_int
        bh[N-1] += 1.0 / self._Rh_ext
        dh_[N-1]+= T_ext / self._Rh_ext + _HV * (pv_e  - pv2[N-1]) / self._Rv_ext
        ah[0]   = 0.0

        T_new = _thomas(ah, bh, ch, dh_)

        self._phi = phi_new
        self._T   = T_new

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Cell generation & info
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _build_cells(self):
        widths=[]; centers=[]; cmat=[]; lranges=[]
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
    def _make_cells_for_layer(layer):
        L, Nc = layer["thickness"], layer["n_cells"]
        if Nc == 1:
            return np.array([L]), np.array([L / 2])
        half = Nc // 2; r = 1.5
        w0 = L / 2 / sum(r**k for k in range(half + Nc % 2))
        hw = np.array([w0 * r**k for k in range(half)])
        ws = (np.concatenate([hw, hw[::-1]]) if Nc % 2 == 0
              else np.concatenate([hw, [w0 * r**half], hw[::-1]]))
        fc = np.concatenate([[0.0], np.cumsum(ws)])
        return ws, 0.5 * (fc[:-1] + fc[1:])

    def _print_info(self):
        vb_l, vb_r = self._vb_int
        print("壁体セル構成 (室内→室外):")
        for m, (s, e) in enumerate(self._lranges):
            print(f"  {self._layers[m]['name']:8s}: "
                  f"cells {s:2d}–{e-1:2d}  "
                  f"{self._layers[m]['thickness']*1000:6.1f} mm")
        print(f"  防湿シート: cells {self._vb_L}–{self._vb_R} の界面 "
              f"({self._layers[vb_l]['name']}/{self._layers[vb_r]['name']}間) "
              f"Sd={VB_MU*VB_D:.0f}m")
        print(f"  総セル数: {self.N}")
