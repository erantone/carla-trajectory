#!/usr/bin/env python

"""
Controlador lateral Pure Pursuit com distancia de lookahead (Ld) FIXA.

Convencoes (iguais as do CARLA e do resto do projeto):
  * referencial do carro: x para frente, y para a DIREITA;
  * steer > 0 vira para a direita, steer em [-1, 1].

Lei de controle (modelo de bicicleta):

    alpha = atan2(y_alvo, x_alvo)                # angulo ate o ponto alvo
    delta = atan2(2 * L * sin(alpha), Ld)        # angulo da roda dianteira [rad]
    steer = delta / max_steer_angle              # normalizado para [-1, 1]

onde L e a distancia entre eixos e o ponto alvo e o ponto da rota que fica
exatamente a Ld metros do carro (interpolado entre dois waypoints).
"""

import numpy as np

# Valores de fallback (Lincoln MKZ 2017, o veiculo padrao do CARLA)
DEFAULT_WHEELBASE = 2.85          # m
DEFAULT_MAX_STEER_DEG = 70.0      # graus, max_steer_angle da roda dianteira


class PurePursuitController(object):

    def __init__(self, lookahead_distance=6.0, wheelbase=DEFAULT_WHEELBASE,
                 max_steer_angle_deg=DEFAULT_MAX_STEER_DEG):
        """
        :param lookahead_distance: Ld fixo em metros (ajuste manual)
        :param wheelbase: distancia entre eixos em metros
        :param max_steer_angle_deg: angulo da roda que corresponde a steer=1
        """
        self._ld = 1.0
        self.set_lookahead_distance(lookahead_distance)
        self.wheelbase = float(wheelbase)
        self.max_steer_rad = np.deg2rad(float(max_steer_angle_deg))

        # ultimo ponto alvo (coordenadas do mundo), util para debug/visualizacao
        self.last_target_xy = None

    # ------------------------------------------------------------------ Ld
    @property
    def lookahead_distance(self):
        return self._ld

    def set_lookahead_distance(self, ld):
        """Ajusta o Ld manualmente (pode ser chamado a qualquer momento)."""
        ld = float(ld)
        if ld <= 0.0:
            raise ValueError('lookahead_distance deve ser > 0, recebido %s' % ld)
        self._ld = ld

    # ------------------------------------------------------- parametros do carro
    def configure_from_vehicle(self, vehicle):
        """
        Le distancia entre eixos e angulo maximo de direcao do carla.Vehicle.
        Se algo falhar ou vier fora do esperado, mantem os valores atuais.
        """
        try:
            physics = vehicle.get_physics_control()
            wheels = physics.wheels  # FL, FR, RL, RR
            front = 0.5 * (np.array([wheels[0].position.x, wheels[0].position.y]) +
                           np.array([wheels[1].position.x, wheels[1].position.y]))
            rear = 0.5 * (np.array([wheels[2].position.x, wheels[2].position.y]) +
                          np.array([wheels[3].position.x, wheels[3].position.y]))
            wheelbase = np.linalg.norm(front - rear) / 100.0  # cm -> m
            if 1.5 < wheelbase < 5.0:
                self.wheelbase = float(wheelbase)

            max_steer = float(wheels[0].max_steer_angle)
            if 5.0 < max_steer <= 90.0:
                self.max_steer_rad = np.deg2rad(max_steer)
        except Exception:
            pass
        return self

    # ---------------------------------------------------------- ponto alvo
    def _find_target(self, route_xy, ego_xy):
        """
        Primeiro ponto da rota a Ld metros do carro, interpolando entre os
        dois waypoints que cruzam o circulo de raio Ld. Se a rota acabar antes
        de chegar a Ld, usa o ultimo ponto.
        """
        ld = self._ld
        prev = None
        for p in route_xy:
            p = np.asarray(p, dtype=np.float64)
            if np.linalg.norm(p - ego_xy) >= ld:
                if prev is None:
                    return p
                # resolve |prev + t (p - prev) - ego| = Ld, t em (0, 1]
                f = prev - ego_xy
                d = p - prev
                a = np.dot(d, d)
                b = 2.0 * np.dot(f, d)
                c = np.dot(f, f) - ld * ld
                disc = max(b * b - 4.0 * a * c, 0.0)
                t = (-b + np.sqrt(disc)) / (2.0 * a) if a > 1e-12 else 1.0
                return prev + np.clip(t, 0.0, 1.0) * d
            prev = p
        return prev  # None se a rota estiver vazia

    # ------------------------------------------------------------- controle
    def compute_steer(self, route_xy, ego_xy, ego_yaw_rad):
        """
        :param route_xy: iteravel de (x, y) no mundo, a partir do carro para frente
        :param ego_xy: (x, y) do carro no mundo
        :param ego_yaw_rad: yaw do carro em radianos
        :return: steer normalizado em [-1, 1]
        """
        ego_xy = np.asarray(ego_xy, dtype=np.float64)
        target = self._find_target(route_xy, ego_xy)
        if target is None:
            self.last_target_xy = None
            return 0.0
        self.last_target_xy = (float(target[0]), float(target[1]))

        # alvo no referencial do carro (x frente, y direita)
        dx, dy = target - ego_xy
        c, s = np.cos(ego_yaw_rad), np.sin(ego_yaw_rad)
        x_l = c * dx + s * dy
        y_l = -s * dx + c * dy

        dist = max(np.hypot(x_l, y_l), 1e-3)  # = Ld, exceto no fim da rota
        alpha = np.arctan2(y_l, x_l)
        delta = np.arctan2(2.0 * self.wheelbase * np.sin(alpha), dist)

        return float(np.clip(delta / self.max_steer_rad, -1.0, 1.0))
