"""
room.py — RoomModel: 室内湿度連成モデル
=========================================

室内水分収支方程式:
  ρ_air · V · dC/dt = Q · (C_ext − C) − hm · A · (C·Rv·TK − pv_surf)
                       ↑換気                  ↑壁面対流 (C で線形化)

陰的 Euler で解く (τ_wall ≈ 218s ≪ dt=3600s のため陽的は不安定):
  C^{n+1} = (ρV/dt · Cⁿ + Q · C_ext + hm·A · pv_surf^n)
           / (ρV/dt + Q + hm·A·Rv·TK)

室内温度は一定 (T_in = const) と仮定。

使い方:
  from room import RoomModel
  from wall import WallModel

  room = RoomModel(wall, L=1.820, W=2.730, H=2.400,
                   A_abs=2.730*2.400, ach=0.5, T_in=20.0, phi_in0=0.5)
  room.sync_to_wall()          # warm-up 後の初期化
  room.step(T_ext, phi_ext, dt)
"""

from __future__ import annotations
import numpy as np
from materials import (
    RHO_AIR, T_REF, RV_WV, P_AMBIENT,
    p_sat, phi_to_C, C_to_phi,
)
from wall import WallModel


class RoomModel:
    """
    室内空気の湿度を壁体 HAM と連成させるモデル。

    Parameters
    ----------
    wall    : WallModel  (参照を保持して phi_surf, T_surf を取得)
    L, W, H : 部屋の寸法 [m]
    A_abs   : 吸放湿壁の面積 [m²]  (他の面は完全断湿)
    ach     : 換気回数 [1/h]
    T_in    : 室内温度 [°C]  (一定)
    phi_in0 : 初期室内相対湿度 [-]
    """

    def __init__(
        self,
        wall   : WallModel,
        L      : float = 1.820,
        W      : float = 2.730,
        H      : float = 2.400,
        A_abs  : float | None = None,
        ach    : float = 0.5,
        T_in   : float = 20.0,
        phi_in0: float = 0.50,
    ) -> None:
        self._wall  = wall
        self.T_in   = T_in
        self.V      = L * W * H
        self.A_abs  = A_abs if A_abs is not None else W * H
        self.Q_inf  = ach * self.V / 3600.0   # [m³/s]
        self._ach   = ach

        # 室内絶対湿度 [kg/m³]
        self._C     = phi_to_C(phi_in0, T_in)

        self._print_info(L, W, H, ach)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Public properties
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    @property
    def phi_room(self) -> float:
        """室内相対湿度 φ [-]"""
        return C_to_phi(self._C, self.T_in)

    @property
    def C_room(self) -> float:
        """室内絶対湿度 C [kg/m³]"""
        return self._C

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Public methods
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def sync_to_wall(self) -> None:
        """
        Warm-up 完了後に室内湿度を壁面状態と釣り合う平衡値に初期化する。

        定常収支:
          0 = Q · (C_ext − C*) − hm · A · (C* · Rv · TK − pv_surf)
          → C* = (Q · C_ext + hm · A · pv_surf) / (Q + hm · A · Rv · TK)

        ※ この値はメインループの陰的スキームと同じ式の dt→∞ 極限。
        """
        raise RuntimeError(
            "sync_to_wall() には C_ext が必要です。"
            "sync_to_wall_with(T_ext, phi_ext) を使ってください。"
        )

    def sync_to_wall_with(self, T_ext: float, phi_ext: float) -> None:
        """
        Warm-up 完了後の壁面状態と換気が釣り合う平衡室内湿度に初期化。

        Parameters
        ----------
        T_ext   : warm-up に使った室外温度 [°C]
        phi_ext : warm-up に使った室外相対湿度 [-]
        """
        T_K     = self.T_in + T_REF
        ps_in   = p_sat(self.T_in)
        hm      = self._wall.hm_int
        pv_surf = self._wall.phi[0] * p_sat(self._wall.T[0])
        C_ext   = phi_to_C(phi_ext, T_ext)

        self._C = max(
            (self.Q_inf * C_ext + hm * self.A_abs * pv_surf)
            / (self.Q_inf + hm * self.A_abs * RV_WV * T_K),
            1e-6,
        )
        print(f"  室内湿度初期化 (sync): phi_room={self.phi_room:.4f}")

    def step(self, T_ext: float, phi_ext: float, dt: float = 3600.0) -> None:
        """
        室内水分収支を1ステップ解く (陰的 Euler)。

        wall.step() を先に呼んでから本メソッドを呼ぶこと。
        壁面の φ[0], T[0] は wall の @property から取得する。

        Parameters
        ----------
        T_ext   : 室外温度 [°C]
        phi_ext : 室外相対湿度 [-]
        dt      : タイムステップ [s]
        """
        T_K     = self.T_in + T_REF
        hm      = self._wall.hm_int
        pv_surf = self._wall.phi[0] * p_sat(self._wall.T[0])
        C_ext   = phi_to_C(phi_ext, T_ext)

        # 陰的スキーム:
        #   C^{n+1} · (ρV/dt + Q + hm·A·Rv·TK)
        #   = ρV/dt · Cⁿ + Q · C_ext + hm·A · pv_surf
        den = RHO_AIR * self.V / dt + self.Q_inf + hm * self.A_abs * RV_WV * T_K
        num = RHO_AIR * self.V / dt * self._C + self.Q_inf * C_ext \
              + hm * self.A_abs * pv_surf
        self._C = max(num / den, 1e-6)

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Private
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    def _print_info(self, L, W, H, ach) -> None:
        print(f"部屋: {L*1000:.0f}×{W*1000:.0f}×{H*1000:.0f} mm")
        print(f"  室容積: {self.V:.3f} m³")
        print(f"  吸放湿壁: {self.A_abs:.3f} m²")
        print(f"  換気量: {self.Q_inf*3600:.3f} m³/h  ({ach} ACH)")
