"""
Resolve os exercícios de 07_pure_pursuit_integracao_classificador.ipynb com base no projeto carla-bc.

O notebook monta a parte final da arquitetura, sem CARLA:
    BEV + comando -> classificador -> trajetória (protótipo) -> Pure Pursuit -> veículo cinemático.

Exercício 1: lookahead {1,2,3,5} m x velocidade {2,3,5} m/s       -> ex1_*.csv/png
Exercício 2: ponto-alvo em cinco poses                              -> ex2_ponto_alvo_5_poses.png
Exercício 3: biblioteca com curva mais acentuada; quando o controlador falha
                                                                    -> ex3_*.csv/png
Exercício 4: classificador REAL (BEV + comando), sem a rota futura  -> ex4_6_*  (precisa dos modelos)
Exercício 5: replanejar a cada passo x 5 Hz (com e sem reconverter) -> ex5_*.csv/png
Exercício 6: tabela rota correta / top-1 / top-1 + offset / teto    -> ex4_6_tabela_fontes.csv
Exercício 7: relatório de duas páginas                              -> relatorio_rascunho.md (rascunho com números)

CONVENÇÕES. O notebook usa y à ESQUERDA e esterçamento positivo à esquerda (matemática 2D). Os dados
do projeto (tau, protótipos) usam y à DIREITA, como o CARLA. As conversões estão em
y_direita_para_esquerda, pose_carla_para_matematica e esterco_para_carla, com testes (--autoteste).

Uso:
    python pure_pursuit_integracao.py                  # exercícios 1, 2, 3, 5 e 6 (didáticos) + 4/6 reais se houver modelos
    python pure_pursuit_integracao.py --sem-modelos    # só a parte que não precisa de modelos treinados
    python pure_pursuit_integracao.py --autoteste      # confere as contas com dados sintéticos
"""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

WHEELBASE = 2.7      # distância entre eixos (m), como no notebook
MAX_STEER = 0.55     # limite de esterçamento (rad), como no notebook
DT_TAU = 0.1         # intervalo de tempo entre os pontos de tau no dataset do projeto (s)


# --------------------------------------------------------------------------
# Convenções: projeto/CARLA (y à direita) <-> notebook (y à esquerda)
# --------------------------------------------------------------------------
def y_direita_para_esquerda(pts):
    """Pontos locais do PROJETO (x frente, y direita) -> NOTEBOOK (x frente, y esquerda)."""
    pts = np.array(pts, dtype=float)
    pts[..., 1] = -pts[..., 1]
    return pts


def pose_carla_para_matematica(x, y, yaw):
    """
    Pose no mundo do CARLA (yaw horário visto de cima, y para baixo) -> mundo matemático
    (yaw anti-horário, y para cima): espelha y e inverte o sentido do yaw.
    """
    return np.array([x, -y, -yaw], dtype=float)


def esterco_para_carla(steer_esq_rad, max_steer_rad):
    """Esterçamento do notebook (rad, + à esquerda) -> steer NORMALIZADO do carla.VehicleControl (+ à direita)."""
    return float(np.clip(-steer_esq_rad / max_steer_rad, -1.0, 1.0))


# --------------------------------------------------------------------------
# Funções do notebook (portadas; lookahead_target vetorizado)
# --------------------------------------------------------------------------
def global_to_local(points_xy, pose):
    """Mundo (x, y) -> frame do eixo traseiro: +x frente, +y esquerda."""
    x, y, yaw = pose
    d = np.asarray(points_xy, dtype=float) - np.array([x, y])
    c, s = np.cos(yaw), np.sin(yaw)
    return d @ np.array([[c, s], [-s, c]]).T


def local_to_global(points_local, pose):
    """Frame do eixo traseiro -> mundo (matemático 2D, yaw anti-horário)."""
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return np.asarray(points_local, dtype=float) @ np.array([[c, -s], [s, c]]).T + np.array([x, y])


def lookahead_target(local_path, lookahead):
    """
    Ponto-alvo num caminho local (N, 2): primeira interseção de um círculo de raio `lookahead`
    (centrado no eixo traseiro) com a polilinha, só à frente do carro (x > 0). Sem interseção,
    usa o ponto à frente cuja distância é mais próxima do lookahead.
    Mesma lógica do notebook, vetorizada sobre os segmentos (testada contra a versão em laço).
    """
    P = np.asarray(local_path, dtype=float)
    if len(P) == 0:
        return None
    radius = max(float(lookahead), 1e-3)
    if len(P) >= 2:
        a, b = P[:-1], P[1:]
        d = b - a
        A = (d * d).sum(axis=1)
        B = 2.0 * (a * d).sum(axis=1)
        C = (a * a).sum(axis=1) - radius ** 2
        disc = B * B - 4.0 * A * C
        ok = (A >= 1e-12) & (disc >= 0.0)
        sq = np.sqrt(np.where(ok, disc, 0.0))
        den = 2.0 * np.where(A >= 1e-12, A, 1.0)
        t1, t2 = (-B - sq) / den, (-B + sq) / den
        p1, p2 = a + t1[:, None] * d, a + t2[:, None] * d
        v1 = ok & (t1 >= 0) & (t1 <= 1) & (p1[:, 0] > 0)
        v2 = ok & (t2 >= 0) & (t2 <= 1) & (p2[:, 0] > 0)
        alguma = v1 | v2
        if alguma.any():
            i = int(np.argmax(alguma))
            return p1[i] if v1[i] else p2[i]
    ahead = P[P[:, 0] > 0]
    if len(ahead) == 0:
        return None
    return ahead[np.argmin(np.abs(np.linalg.norm(ahead, axis=1) - radius))]


def pure_pursuit(local_path, wheelbase=WHEELBASE, lookahead=3.0, max_steer=MAX_STEER):
    """Devolve (esterçamento em rad, positivo à esquerda; ponto-alvo)."""
    target = lookahead_target(local_path, lookahead)
    if target is None:
        return 0.0, None
    L2 = float(target @ target)
    if L2 < 1e-8:
        return 0.0, target
    curvature = 2.0 * target[1] / L2
    steering = np.arctan(wheelbase * curvature)
    return float(np.clip(steering, -max_steer, max_steer)), target


@dataclass
class CarState:
    x: float = 0.0
    y: float = -0.5
    yaw: float = 0.0
    v: float = 2.0

    def pose(self):
        return np.array([self.x, self.y, self.yaw])

    def pos(self):
        return np.array([self.x, self.y])


def bicycle_step(state, steer, accel, dt, wheelbase=WHEELBASE):
    """Integração de Euler do modelo cinemático de bicicleta (referência: eixo traseiro)."""
    return CarState(
        x=state.x + dt * state.v * np.cos(state.yaw),
        y=state.y + dt * state.v * np.sin(state.yaw),
        yaw=state.yaw + dt * state.v * np.tan(steer) / wheelbase,
        v=max(0.0, state.v + dt * accel),
    )


class SpeedPID:
    def __init__(self, kp=1.5, ki=0.08, kd=0.0, a_min=-3.0, a_max=2.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.a_min, self.a_max = a_min, a_max
        self.integral, self.prev_error = 0.0, None

    def __call__(self, vref, v, dt):
        error = vref - v
        self.integral = np.clip(self.integral + error * dt, -3, 3)
        derivative = 0.0 if self.prev_error is None else (error - self.prev_error) / dt
        self.prev_error = error
        return float(np.clip(self.kp * error + self.ki * self.integral + self.kd * derivative, self.a_min, self.a_max))


# --------------------------------------------------------------------------
# Rotas
# --------------------------------------------------------------------------
def resample_path(pts, spacing=0.05):
    """Reamostra uma polilinha em passos uniformes de comprimento de arco (remove pontos repetidos)."""
    pts = np.asarray(pts, dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    pts = pts[np.concatenate([[True], seg > 1e-6])]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(int(s[-1] / spacing) + 1, 2)
    si = np.linspace(0.0, s[-1], n)
    return np.column_stack([np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])])


@dataclass
class Route:
    pts: np.ndarray
    s: np.ndarray

    @classmethod
    def from_points(cls, pts, spacing=0.05):
        p = resample_path(pts, spacing)
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        return cls(p, s)

    @property
    def length(self):
        return float(self.s[-1])

    @property
    def ds(self):
        return float(self.s[1] - self.s[0])

    def nearest(self, p, hint=None, window_m=25.0):
        """Índice do ponto mais próximo; com `hint`, procura só à frente dele (evita saltar para outro trecho)."""
        lo = 0 if hint is None else int(hint)
        hi = len(self.pts) if hint is None else min(len(self.pts), lo + int(window_m / self.ds) + 1)
        return lo + int(np.argmin(((self.pts[lo:hi] - p) ** 2).sum(axis=1)))


def create_reference_path(n=1000):
    """O percurso do notebook: duas transições curvas suaves."""
    x = np.linspace(0, 52, n)
    y = 2.1 * (np.tanh((x - 12) / 3.5) - np.tanh((x - 30) / 3.5))
    return np.column_stack([x, y])


def make_turn_route(radius, angle_deg=90.0, straight_m=15.0, direction='left'):
    """Reta, arco de raio `radius` e reta. direction='left' vira à esquerda (y > 0)."""
    th = np.deg2rad(angle_deg)
    t = np.linspace(0, th, max(int(radius * th / 0.05), 20))
    arc = np.column_stack([straight_m + radius * np.sin(t), radius * (1 - np.cos(t))])
    head = np.array([np.cos(th), np.sin(th)])
    pts = np.vstack([
        np.column_stack([np.linspace(0, straight_m, int(straight_m / 0.05)), np.zeros(int(straight_m / 0.05))]),
        arc,
        arc[-1] + np.outer(np.linspace(0, straight_m, int(straight_m / 0.05))[1:], head),
    ])
    if direction == 'right':
        pts[:, 1] *= -1
    return Route.from_points(pts)


def initial_state(route, lateral_offset=-0.5, v0=2.0):
    """Estado inicial do notebook: 0,5 m à direita do início da rota, alinhado com ela, a 2 m/s."""
    p0, p1 = route.pts[0], route.pts[min(5, len(route.pts) - 1)]
    yaw = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    pos = p0 + lateral_offset * np.array([-np.sin(yaw), np.cos(yaw)])
    return CarState(x=float(pos[0]), y=float(pos[1]), yaw=yaw, v=v0)


# --------------------------------------------------------------------------
# Biblioteca de protótipos e classificador didático
# --------------------------------------------------------------------------
def make_demo_prototypes(K=15, H=45, step_m=0.22, kmax=0.048):
    """Biblioteca do notebook: parábolas y = 0,5·k·x². Boa só para curvas suaves."""
    x = np.arange(1, H + 1, dtype=float) * step_m
    ks = np.linspace(-kmax, kmax, K)
    return np.stack([np.column_stack([x, 0.5 * k * x ** 2]) for k in ks]), ks


def make_arc_prototypes(K=15, H=45, step_m=0.22, kmax=0.25):
    """Arcos EXATOS de curvatura k (pontos a cada `step_m` metros de comprimento de arco)."""
    s = np.arange(1, H + 1, dtype=float) * step_m
    ks = np.linspace(-kmax, kmax, K)
    protos = []
    for k in ks:
        if abs(k) < 1e-9:
            protos.append(np.column_stack([s, np.zeros(H)]))
        else:
            protos.append(np.column_stack([np.sin(k * s) / k, (1 - np.cos(k * s)) / k]))
    return np.stack(protos), ks


def route_match_classifier(local_route, prototypes, top_m=5, temperature=0.08):
    """
    Classificador DIDÁTICO: pontua cada protótipo pela distância (ao quadrado, em média) de seus pontos
    ao ponto mais próximo da rota à frente. USA A ROTA FUTURA (informação privilegiada); NÃO é uma rede.
    Generaliza o do notebook (que interpola y(x) e só vale quando x cresce sempre) para rotas com curvas fechadas.
    """
    K = len(prototypes)
    front = np.asarray(local_route, dtype=float)
    front = front[front[:, 0] > -0.5] if len(front) else front
    if len(front) < 2:
        probs = np.ones(K) / K
    else:
        if len(front) > 300:
            front = front[::int(np.ceil(len(front) / 300))]
        d = np.linalg.norm(prototypes[:, :, None, :] - front[None, None, :, :], axis=-1).min(axis=2)
        logits = -(d ** 2).mean(axis=1) / temperature
        logits -= logits.max()
        probs = np.exp(logits) / np.exp(logits).sum()
    return probs, np.argsort(probs)[-top_m:][::-1]


def aligned_ade(traj, local_route):
    """ADE entre uma trajetória e a rota local COMPARANDO POR COMPRIMENTO DE ARCO (ponto i com o ponto da rota
    à mesma distância percorrida). Critério diferente do classificador didático; serve de 'teto' de seleção."""
    traj = np.asarray(traj, dtype=float)
    R = np.asarray(local_route, dtype=float)
    R = R[R[:, 0] > -0.5]
    if len(R) < 2:
        return float('inf')
    sr = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
    # comprimento de arco de cada ponto da trajetória, medido a partir do carro (origem): inclui o 1º trecho
    st = np.cumsum(np.concatenate([[np.linalg.norm(traj[0])], np.linalg.norm(np.diff(traj, axis=0), axis=1)]))
    ref = np.column_stack([np.interp(st, sr, R[:, 0]), np.interp(st, sr, R[:, 1])])
    return float(np.linalg.norm(traj - ref, axis=1).mean())


def plano_demo(route, prototypes, selecao='top1', top_m=5, ahead_m=10.0):
    """Planejador didático: devolve o plano em coordenadas GLOBAIS (o que o notebook armazena a cada replanejamento)."""
    n_ahead = int(ahead_m / route.ds)

    def fn(state, idx):
        local_route = global_to_local(route.pts[idx: idx + n_ahead], state.pose())
        probs, topM = route_match_classifier(local_route, prototypes, top_m)
        if selecao == 'top1':
            chosen = prototypes[topM[0]]
        elif selecao == 'oracle_top5':
            chosen = min((prototypes[j] for j in topM), key=lambda t: aligned_ade(t, local_route))
        else:
            raise ValueError(selecao)
        return local_to_global(chosen, state.pose())
    return fn


# --------------------------------------------------------------------------
# Simulação em malha fechada
# --------------------------------------------------------------------------
def simular(route, plano_fn=None, lookahead=3.0, dt=0.05, plan_dt=0.2, vref=3.0, T=None,
            wheelbase=WHEELBASE, max_steer=MAX_STEER, reconverter=True,
            lateral_offset=-0.5, v0=2.0, ahead_m=10.0):
    """
    plano_fn=None  -> usa a própria rota (oráculo): reconstrói o trecho à frente a cada passo de controle.
    plano_fn(state, idx) -> plano em coordenadas globais (N, 2), recalculado a cada `plan_dt` s.
    reconverter=True  -> a cada passo de controle, o plano é reconvertido para o frame ATUAL do carro (correto).
    reconverter=False -> reutiliza o plano local do instante do planejamento (o erro comum que o notebook alerta).
    """
    if T is None:
        T = route.length / max(0.8 * vref, 0.5) + 6.0
    every = max(1, int(round(plan_dt / dt)))
    n_ahead = int(ahead_m / route.ds)
    state = initial_state(route, lateral_offset, v0)
    pid = SpeedPID()
    world_plan, local_snap, hint, n_replans, completed = None, None, None, 0, False
    hist = []
    for k in range(int(T / dt)):
        idx = route.nearest(state.pos(), hint)
        hint = idx
        if plano_fn is None:
            local = global_to_local(route.pts[idx: idx + n_ahead], state.pose())
        else:
            if world_plan is None or k % every == 0:
                world_plan = plano_fn(state, idx)
                local_snap = global_to_local(world_plan, state.pose())
                n_replans += 1
            local = global_to_local(world_plan, state.pose()) if reconverter else local_snap
        steer, _ = pure_pursuit(local, wheelbase, lookahead, max_steer)
        accel = pid(vref, state.v, dt)
        err = float(np.linalg.norm(route.pts[idx] - state.pos()))
        hist.append([k * dt, state.x, state.y, state.yaw, state.v, steer, err, idx])
        if idx >= len(route.pts) - 3:
            completed = True
            break
        state = bicycle_step(state, steer, accel, dt, wheelbase)
    return {'hist': np.asarray(hist), 'completed': completed, 'n_replans': n_replans, 'n_pts': len(route.pts)}


def control_metrics(sim):
    h = sim['hist']
    return {
        'erro_lateral_medio_m': float(h[:, 6].mean()),
        'erro_lateral_max_m': float(h[:, 6].max()),
        'erro_lateral_max_apos_4s_m': float(h[h[:, 0] >= 4.0, 6].max()) if (h[:, 0] >= 4.0).any() else float('nan'),
        'esterco_rms_rad': float(np.sqrt(np.mean(h[:, 5] ** 2))),
        'variacao_esterco_media_rad': float(np.mean(np.abs(np.diff(h[:, 5])))) if len(h) > 1 else 0.0,
        'velocidade_media_m_s': float(h[:, 4].mean()),
        'progresso': float(np.clip(h[-1, 7] / (sim['n_pts'] - 1), 0, 1)),
        'completou': bool(sim['completed']),
        'replanejamentos': int(sim['n_replans']),
    }


def salvar_csv(path, linhas):
    if not linhas:
        return
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        for l in linhas:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in l.items()})


# --------------------------------------------------------------------------
# Exercício 1: lookahead x velocidade
# --------------------------------------------------------------------------
def ex1_lookahead_velocidade(args, out_dir):
    route = Route.from_points(create_reference_path())
    linhas = []
    for v in args.velocidades:
        for ld in args.lookaheads:
            m = control_metrics(simular(route, None, lookahead=ld, vref=v))
            linhas.append({'velocidade_m_s': v, 'lookahead_m': ld, **m})
    print('\n=== Exercício 1: lookahead x velocidade (rota correta, percurso do notebook) ===')
    print('(o erro máximo de 0,5 m é o deslocamento inicial do notebook; a coluna "máx após 4 s" mostra o que sobra depois)')
    print(f"{'v (m/s)':>8}{'Ld (m)':>8}{'erro médio':>12}{'erro máx':>10}{'máx após 4 s':>14}{'Δ esterço':>11}{'progresso':>11}")
    for l in linhas:
        print(f"{l['velocidade_m_s']:>8.1f}{l['lookahead_m']:>8.1f}{l['erro_lateral_medio_m']:>12.3f}"
              f"{l['erro_lateral_max_m']:>10.3f}{l['erro_lateral_max_apos_4s_m']:>14.3f}"
              f"{l['variacao_esterco_media_rad']:>11.4f}{l['progresso']:>11.2f}")
    salvar_csv(out_dir / 'ex1_tabela_lookahead_velocidade.csv', linhas)

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, chave, titulo in zip(axes, ('erro_lateral_medio_m', 'erro_lateral_max_m', 'variacao_esterco_media_rad'),
                                 ('Erro lateral médio (m)', 'Erro lateral máximo (m)', 'Variação média do esterçamento (rad/passo)')):
        for v in args.velocidades:
            sel = [l for l in linhas if l['velocidade_m_s'] == v]
            ax.plot([l['lookahead_m'] for l in sel], [l[chave] for l in sel], marker='o', label=f'{v:g} m/s')
        ax.set_xlabel('lookahead Ld (m)')
        ax.set_title(titulo, fontsize=10)
        ax.grid(True)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'ex1_lookahead_velocidade.png')
    plt.close(fig)
    return {'tabela': linhas}


# --------------------------------------------------------------------------
# Exercício 2: ponto-alvo em cinco poses
# --------------------------------------------------------------------------
def ex2_ponto_alvo(args, out_dir, lookahead=3.0, vref=3.0):
    route = Route.from_points(create_reference_path())
    sim = simular(route, None, lookahead=lookahead, vref=vref)
    h = sim['hist']
    marcos = np.linspace(len(h) * 0.08, len(h) * 0.92, 5).astype(int)
    n_ahead = int(10.0 / route.ds)
    fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
    for ax, k in zip(axes, marcos):
        st = CarState(x=h[k, 1], y=h[k, 2], yaw=h[k, 3], v=h[k, 4])
        idx = int(h[k, 7])
        local = global_to_local(route.pts[idx: idx + n_ahead], st.pose())
        steer, tgt = pure_pursuit(local, lookahead=lookahead)
        ax.plot(route.pts[:, 0], route.pts[:, 1], 'k--', linewidth=0.8, label='rota')
        ax.plot(h[:k + 1, 1], h[:k + 1, 2], color='tab:blue', label='percurso')
        th = np.linspace(0, 2 * np.pi, 100)
        ax.plot(st.x + lookahead * np.cos(th), st.y + lookahead * np.sin(th), color='gray', linewidth=0.6)
        ax.annotate('', xy=(st.x + 1.2 * np.cos(st.yaw), st.y + 1.2 * np.sin(st.yaw)), xytext=(st.x, st.y),
                    arrowprops=dict(arrowstyle='->', color='tab:blue'))
        if tgt is not None:
            gt = local_to_global(tgt[None], st.pose())[0]
            ax.plot([st.x, gt[0]], [st.y, gt[1]], color='tab:orange')
            ax.scatter([gt[0]], [gt[1]], marker='*', s=140, color='tab:orange', zorder=5, label='ponto-alvo')
        ax.scatter([st.x], [st.y], marker='s', color='k', zorder=6)
        ax.set_xlim(st.x - lookahead - 1.5, st.x + lookahead + 3.5)
        ax.set_ylim(st.y - lookahead - 1.5, st.y + lookahead + 1.5)
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.set_title(f't = {h[k, 0]:.1f} s | esterço = {np.rad2deg(steer):+.1f}° (+ = esquerda)', fontsize=8)
    axes[0].legend(fontsize=7, loc='upper left')
    fig.suptitle(f'Ponto-alvo (Ld = {lookahead:g} m) em cinco poses ao longo do percurso', fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / 'ex2_ponto_alvo_5_poses.png')
    plt.close(fig)
    print('\n=== Exercício 2: figura com o ponto-alvo em 5 poses -> ex2_ponto_alvo_5_poses.png ===')
    return {'instantes_s': [float(h[k, 0]) for k in marcos]}


# --------------------------------------------------------------------------
# Exercício 3: curva mais acentuada
# --------------------------------------------------------------------------
def _horizonte(lib):
    """Comprimento (m) do protótipo do meio da biblioteca (o reto): quanto à frente o plano enxerga."""
    return float(np.linalg.norm(lib[len(lib) // 2][-1]))


def ex3_curva_acentuada(args, out_dir, vref=3.0):
    lib_nb, _ = make_demo_prototypes()
    lib_arc, _ = make_arc_prototypes(kmax=args.kmax_nova)
    lib_curta, _ = make_arc_prototypes(K=15, H=23, step_m=0.22, kmax=args.kmax_nova)
    bibliotecas = (('lib_notebook', lib_nb, 'lib notebook'), ('lib_arcos', lib_arc, 'lib arcos'),
                   ('lib_arcos_curtos', lib_curta, 'arcos 5 m'))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    for ax, (_, lib, _), titulo in zip(axes, bibliotecas, (
            'Notebook: parábolas, |κ| ≤ 0,048 (raio ≥ 21 m), horizonte 9,9 m',
            f'Arcos exatos, |κ| ≤ {args.kmax_nova:g} (raio ≥ {1 / args.kmax_nova:.0f} m), horizonte 9,9 m',
            f'Arcos exatos, |κ| ≤ {args.kmax_nova:g}, horizonte curto de 5,1 m')):
        for p in lib:
            ax.plot(p[:, 0], p[:, 1], alpha=0.7)
        ax.scatter([0], [0], marker='s', color='k')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.set_title(titulo, fontsize=9)
        ax.set_xlabel('frente (m)')
        ax.set_ylabel('esquerda (m)')
    fig.tight_layout()
    fig.savefig(out_dir / 'ex3_bibliotecas.png')
    plt.close(fig)

    r_min = WHEELBASE / np.tan(MAX_STEER)
    # Aqui o carro começa SOBRE a rota e já na velocidade de cruzeiro: o deslocamento inicial de 0,5 m do
    # exercício 1 (que testa a convergência) apareceria como erro constante e esconderia o efeito da curva.
    inicio = dict(lateral_offset=0.0, v0=vref)
    print('\n=== Exercício 3: quando o controlador deixa de seguir uma curva (curva de 90°, v = 3 m/s) ===')
    print(f'Limite físico do modelo: raio mínimo = L / tan(δmax) = {WHEELBASE} / tan({MAX_STEER}) = {r_min:.2f} m '
          f'(κmax = {1 / r_min:.3f} 1/m)')
    lookaheads = [1.5, 3.0, 5.5]
    linhas = []
    for R in args.raios:
        route = make_turn_route(R)
        row = {'raio_m': R, 'curvatura_1_m': 1.0 / R}
        for ld in lookaheads:
            m = control_metrics(simular(route, None, lookahead=ld, vref=vref, **inicio))
            row[f'oraculo_Ld{ld:g}_max'] = m['erro_lateral_max_m']
            row[f'oraculo_Ld{ld:g}_ok'] = (m['completou'] and m['erro_lateral_max_m'] <= args.limiar_falha)
        for chave, lib, _ in bibliotecas:
            plano = plano_demo(route, lib, ahead_m=_horizonte(lib) + 0.5)
            m = control_metrics(simular(route, plano, lookahead=3.0, vref=vref, **inicio))
            row[f'{chave}_max'] = m['erro_lateral_max_m']
            row[f'{chave}_ok'] = (m['completou'] and m['erro_lateral_max_m'] <= args.limiar_falha)
        linhas.append(row)
    colunas = [(f'oraculo_Ld{ld:g}', f'oráculo Ld={ld:g}') for ld in lookaheads] + [(c, n) for c, _, n in bibliotecas]
    print(f'(falha = não completar a curva ou erro lateral máximo > {args.limiar_falha} m; "oráculo" = Pure Pursuit na rota correta; '
          f'"lib" = protótipos escolhidos por um classificador didático, Ld = 3 m)')
    print(f"{'raio (m)':>9}{'κ':>7}" + ''.join(f'{n:>16}' for _, n in colunas))
    for r in linhas:
        print(f"{r['raio_m']:>9.1f}{r['curvatura_1_m']:>7.3f}" +
              ''.join(f"{format(r[c + '_max'], '.2f') + (' ok' if r[c + '_ok'] else ' FALHA'):>16}" for c, _ in colunas))
    resumo = {}
    for chave, _ in colunas:
        falhas = [r['raio_m'] for r in linhas if not r[chave + '_ok']]
        resumo[chave] = max(falhas) if falhas else None
    print('\nMaior raio em que cada configuração FALHA (curvas mais fechadas que isso não são seguidas):')
    for k, v in resumo.items():
        print(f'  {k:<22}: ' + ('nenhuma falha na faixa testada' if v is None else f'raio {v:g} m (κ = {1 / v:.3f} 1/m)'))
    print('Leitura: o oráculo com Ld pequeno só falha perto do limite físico (esterçamento saturado); com Ld grande, corta a curva '
          'antes. Nas bibliotecas, o horizonte do protótipo pesa mais que o número de protótipos: um arco de curvatura '
          'constante não representa "curva e depois reta".')
    salvar_csv(out_dir / 'ex3_tabela_raio_curva.csv', linhas)

    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    kappas = [r['curvatura_1_m'] for r in linhas]
    for ld in lookaheads:
        ax.plot(kappas, [r[f'oraculo_Ld{ld:g}_max'] for r in linhas], marker='o', label=f'rota correta, Ld = {ld:g} m')
    for (chave, _, nome), estilo in zip(bibliotecas, ('--', '--', '--')):
        ax.plot(kappas, [r[f'{chave}_max'] for r in linhas], marker='s', linestyle=estilo, label=f'protótipos: {nome}')
    ax.axhline(args.limiar_falha, color='red', linewidth=0.8)
    ax.axvline(1 / r_min, color='gray', linestyle=':', label=f'limite físico κmax = {1 / r_min:.3f}')
    ax.axvline(0.048, color='tab:purple', linestyle=':', label='κmax da biblioteca do notebook')
    ax.set_ylim(0, max(2.5, args.limiar_falha * 3))
    ax.set_xlabel('curvatura da curva, 1/R (1/m)')
    ax.set_ylabel('erro lateral máximo (m), cortado em 2,5 m')
    ax.set_title('Onde o controlador (e a biblioteca) deixam de seguir a curva', fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(out_dir / 'ex3_erro_vs_curvatura.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, R in zip(axes, args.raios_figura):
        route = make_turn_route(R)
        ax.plot(route.pts[:, 0], route.pts[:, 1], 'k--', label='rota')
        h = simular(route, None, lookahead=3.0, vref=vref, **inicio)['hist']
        ax.plot(h[:, 1], h[:, 2], label='rota correta (Ld = 3 m)')
        for chave, lib, nome in bibliotecas[1:]:
            h = simular(route, plano_demo(route, lib, ahead_m=_horizonte(lib) + 0.5), lookahead=3.0, vref=vref, **inicio)['hist']
            ax.plot(h[:, 1], h[:, 2], label=f'protótipos: {nome}')
        ax.set_aspect('equal')
        ax.grid(alpha=0.3)
        ax.set_title(f'curva de raio {R:g} m', fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / 'ex3_trajetorias.png')
    plt.close(fig)
    return {'raio_minimo_teorico_m': float(r_min), 'maior_raio_que_falha': resumo, 'tabela': linhas}


# --------------------------------------------------------------------------
# Exercício 5: replanejamento
# --------------------------------------------------------------------------
def ex5_replanejamento(args, out_dir):
    route = Route.from_points(create_reference_path())
    lib, _ = make_demo_prototypes()
    linhas = []
    for v in args.velocidades_replan:
        for plan_dt in args.plan_intervalos:
            for reconv in ((True,) if abs(plan_dt - 0.05) < 1e-9 else (True, False)):
                sim = simular(route, plano_demo(route, lib), lookahead=3.0, plan_dt=plan_dt, vref=v, reconverter=reconv)
                m = control_metrics(sim)
                modo = ('a cada passo de controle (20 Hz)' if abs(plan_dt - 0.05) < 1e-9
                        else f'{1 / plan_dt:g} Hz, ' + ('reconvertendo' if reconv else 'SEM reconverter'))
                linhas.append({'velocidade_m_s': v, 'plan_dt_s': plan_dt, 'reconverter': reconv, 'modo': modo, **m})
    horizonte = float(np.linalg.norm(lib[len(lib) // 2][-1]))      # comprimento do protótipo reto (m)
    print('\n=== Exercício 5: replanejamento (controle sempre a 20 Hz; protótipos didáticos) ===')
    print(f'Horizonte do plano ≈ {horizonte:.1f} m. O plano acaba antes do próximo replanejamento se v · intervalo > horizonte − Ld; '
          f'intervalo máximo ≈ (horizonte − Ld) / v:  ' +
          ', '.join(f'v = {v:g} m/s -> {max(horizonte - 3.0, 0) / v:.1f} s' for v in args.velocidades_replan))
    print(f"{'v':>4}  {'modo':<34}{'erro médio':>11}{'erro máx':>10}{'Δ esterço':>11}{'replans':>9}")
    for l in linhas:
        print(f"{l['velocidade_m_s']:>4.0f}  {l['modo']:<34}{l['erro_lateral_medio_m']:>11.3f}"
              f"{l['erro_lateral_max_m']:>10.3f}{l['variacao_esterco_media_rad']:>11.4f}{l['replanejamentos']:>9}")
    salvar_csv(out_dir / 'ex5_tabela_replanejamento.csv', linhas)

    fig, axes = plt.subplots(1, len(args.velocidades_replan), figsize=(6.5 * len(args.velocidades_replan), 3.8), squeeze=False)
    for ax, v in zip(axes[0], args.velocidades_replan):
        for reconv, estilo, nome in ((True, '-', 'reconvertendo'), (False, '--', 'SEM reconverter')):
            sel = [l for l in linhas if l['velocidade_m_s'] == v and (l['reconverter'] == reconv or abs(l['plan_dt_s'] - 0.05) < 1e-9)]
            ax.plot([l['plan_dt_s'] for l in sel], [l['erro_lateral_medio_m'] for l in sel], marker='o', linestyle=estilo, label=nome)
        ax.set_xscale('log')
        ax.set_xlabel('intervalo entre replanejamentos (s)')
        ax.set_ylabel('erro lateral médio (m)')
        ax.set_title(f'v = {v:g} m/s', fontsize=10)
        ax.grid(True, which='both', alpha=0.4)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'ex5_replanejamento.png')
    plt.close(fig)
    return {'tabela': linhas}


# --------------------------------------------------------------------------
# Exercícios 4 e 6: classificador (e regressão) reais sobre BEVs reais do dataset (replay)
# --------------------------------------------------------------------------
class ReplayPlanner:
    """
    Plano a partir de observações REAIS gravadas (BEV + comando), sem simular uma BEV nova:
      - o carro simulado procura, à frente, a amostra do dataset cuja pose do especialista está mais perto;
      - o plano (já calculado pelo classificador/regressão para o BEV daquela amostra) fica ancorado na pose
        do ESPECIALISTA e é convertido para o mundo; o carro o segue com Pure Pursuit.
    Limite: a observação NÃO reage ao desvio do carro (o BEV é sempre o do especialista). Testa classificador +
    controlador em cenas reais, mas não a realimentação percepção -> ação. A rota usada é o caminho do especialista.
    """

    def __init__(self, d, fonte, M=5, lam=0.5, janela=80):
        self.d, self.fonte, self.M, self.lam, self.janela = d, fonte, M, lam, janela
        self.P = np.column_stack([d['poses'][:, 0], -d['poses'][:, 1]])           # posições em quadro matemático
        self.yaw = -d['poses'][:, 2]
        self.j = 0
        self.ades = []

    def trajetoria_projeto(self, j):
        d = self.d
        order = np.argsort(-d['logits'][j])[:self.M]
        proto = d['prototypes'][order[0]]
        if self.fonte == 'top1':
            return proto
        if self.fonte == 'regressao':
            return d['reg'][j]
        if self.fonte == 'top1_offset':
            return proto + self.lam * (d['reg'][j] - proto)
        if self.fonte == 'oraculo_topM':    # TETO: usa o futuro real do especialista para escolher entre os top-M
            cand = d['prototypes'][order]
            return cand[np.linalg.norm(cand - d['tau'][j], axis=-1).mean(axis=1).argmin()]
        raise ValueError(self.fonte)

    def __call__(self, state, idx):
        n = len(self.P)
        lo, hi = self.j, min(self.j + self.janela, n)
        self.j = lo + int(np.argmin(np.linalg.norm(self.P[lo:hi] - state.pos(), axis=1)))
        loc_proj = self.trajetoria_projeto(self.j)
        self.ades.append(float(np.linalg.norm(loc_proj - self.d['tau'][self.j], axis=-1).mean()))
        pose_esp = np.array([self.P[self.j, 0], self.P[self.j, 1], self.yaw[self.j]])
        return local_to_global(y_direita_para_esquerda(loc_proj), pose_esp)


def ex4_6_replay(d, args, out_dir, rotulo):
    """d: dict com poses (n,3 CARLA), tau (n,H,2 projeto), logits (n,K), prototypes (K,H,2), reg (n,H,2) ou None."""
    route = Route.from_points(np.column_stack([d['poses'][:, 0], -d['poses'][:, 1]]))
    protos = d['prototypes']
    esp = np.linalg.norm(np.diff(protos, axis=1), axis=-1).mean() / DT_TAU
    print(f'\n=== Exercícios 4 e 6 ({rotulo}): replay em rota de {route.length:.0f} m, {len(d["poses"])} BEVs ===')
    print(f'Velocidade implícita nos protótipos (espaçamento / {DT_TAU} s): {esp:.1f} m/s. '
          f'A simulação usa vref = {args.vref:g} m/s (o especialista andava a 6 m/s).')
    fontes = [('rota correta (oráculo)', None),
              ('protótipo top-1 (classificador real)', 'top1')]
    if d.get('reg') is not None:
        fontes += [('regressão direta (BC-MSE)', 'regressao'),
                   (f'top-1 + offset da regressão (λ={args.lam:g}; aproximação)', 'top1_offset')]
    fontes.append((f'top-{args.M} com seleção oráculo (TETO, usa o futuro real)', 'oraculo_topM'))
    linhas = []
    for nome, fonte in fontes:
        plan = None if fonte is None else ReplayPlanner(d, fonte, args.M, args.lam)
        sim = simular(route, plan, lookahead=args.lookahead, vref=args.vref, plan_dt=args.plan_dt)
        m = control_metrics(sim)
        linhas.append({'fonte': nome, 'ade_predicao_m': (float(np.mean(plan.ades)) if plan and plan.ades else float('nan')),
                       **m, '_hist': sim['hist']})
    print('(EBM: não disponível; entra como mais uma fonte quando existir)')
    print(f"{'fonte da trajetória':<62}{'ADE pred.':>10}{'erro méd.':>10}{'erro máx.':>10}{'Δ esterço':>10}{'progresso':>10}")
    for l in linhas:
        ade = '   -' if np.isnan(l['ade_predicao_m']) else f"{l['ade_predicao_m']:.2f}"
        print(f"{l['fonte']:<62}{ade:>10}{l['erro_lateral_medio_m']:>10.3f}{l['erro_lateral_max_m']:>10.3f}"
              f"{l['variacao_esterco_media_rad']:>10.4f}{l['progresso']:>10.2f}")
    print('ADE pred. = erro de PREDIÇÃO (trajetória prevista x futuro real do especialista); '
          'erro lateral = erro de SEGUIMENTO (percurso x rota).')
    salvar_csv(out_dir / f'ex4_6_tabela_fontes_{rotulo}.csv', [{k: v for k, v in l.items() if k != '_hist'} for l in linhas])

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(route.pts[:, 0], route.pts[:, 1], 'k--', linewidth=1, label='rota (caminho do especialista)')
    for l in linhas:
        h = l['_hist']
        ax.plot(h[:, 1], h[:, 2], linewidth=1.2, label=l['fonte'])
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)  [quadro matemático: y à esquerda]')
    ax.set_title(f'Mesmo Pure Pursuit/PID, trajetórias de origens diferentes ({rotulo})', fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f'ex4_6_percursos_{rotulo}.png')
    plt.close(fig)
    return {'tabela': [{k: v for k, v in l.items() if k != '_hist'} for l in linhas], 'rotulo': rotulo,
            'rota_m': route.length, 'velocidade_implicita_prototipos': float(esp)}


def carregar_replay_real(args):
    """Roda o classificador (05) e a regressão (04) sobre as BEVs de UMA rota de validação. Devolve None se faltar algo."""
    clf_path, ds_path = Path(args.classifier_ckpt), Path(args.dataset)
    if not clf_path.exists() or not ds_path.exists():
        print(f'\n(aviso) exercícios 4 e 6 com o classificador REAL pulados: falta {clf_path if not clf_path.exists() else ds_path}.\n'
              f'        Rode antes: python figuras_trajetorias_futuras.py ; python baseline_regressao_direta.py ; '
              f'python classificador_prototipos_topM.py')
        return None
    import torch
    from baseline_regressao_direta import load_dataset, commands_to_idx, bev_to_uint8
    from baseline_regressao_direta import predict as predict_regression
    from classificador_prototipos_topm import BEVPrototypeClassifier, predict_logits, load_regression_model

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(clf_path, map_location=device, weights_only=False)
    prototypes = np.asarray(ckpt['prototypes'], dtype=np.float32)
    K, H = len(prototypes), int(ckpt['H'])
    bev, tau, command, route_id, t_arr = load_dataset(ds_path)
    with np.load(ds_path) as z:
        poses = z['pose']
    if route_id is None:
        print('\n(aviso) o .npz não tem route_id: não dá para isolar uma rota. Gere-o de novo com figuras_trajetorias_futuras.py.')
        return None
    rota = args.rota_replay
    if rota is None:
        vr = ckpt.get('val_routes') or []
        if not vr:
            print('\n(aviso) o checkpoint não informa as rotas de validação; use --rota-replay.')
            return None
        rota = int(vr[0])
    sel = np.where(route_id == rota)[0]
    sel = sel[np.argsort(t_arr[sel])]
    if len(sel) < 50:
        print(f'\n(aviso) a rota {rota} tem só {len(sel)} amostras; escolha outra com --rota-replay.')
        return None
    bev_u8 = bev_to_uint8(bev[sel])
    cmd_t = torch.from_numpy(commands_to_idx(command)[sel])
    del bev
    model = BEVPrototypeClassifier(K).to(device)
    model.load_state_dict(ckpt['state_dict'])
    logits = predict_logits(model, bev_u8, cmd_t, device)
    reg = None
    carregado = load_regression_model(args.regressor_ckpt, H, device, ckpt.get('val_routes'))
    if carregado is not None:
        modelo_reg, y_scale = carregado
        reg = predict_regression(modelo_reg, bev_u8, cmd_t, y_scale, H, device)
    print(f'\nReplay: rota {rota} (rotas de validação do classificador: {ckpt.get("val_routes")}), {len(sel)} BEVs.')
    return {'poses': poses[sel], 'tau': tau[sel], 'logits': logits, 'prototypes': prototypes, 'reg': reg, 'rota': rota}


# --------------------------------------------------------------------------
# Exercício 6 (versão didática, sem modelos) e Exercício 7 (relatório)
# --------------------------------------------------------------------------
def ex6_tabela_demo(args, out_dir):
    route = Route.from_points(create_reference_path())
    lib, _ = make_demo_prototypes()
    fontes = [('rota correta (oráculo)', None), ('protótipo top-1 (classificador didático)', plano_demo(route, lib, 'top1')),
              ('top-5 com seleção oráculo (TETO)', plano_demo(route, lib, 'oracle_top5'))]
    linhas = []
    print('\n=== Exercício 6 (versão didática, percurso do notebook; o classificador didático usa a rota) ===')
    print(f"{'fonte':<46}{'erro méd.':>10}{'erro máx.':>10}{'Δ esterço':>10}{'progresso':>10}")
    for nome, plan in fontes:
        m = control_metrics(simular(route, plan, lookahead=3.0, vref=args.vref, plan_dt=args.plan_dt))
        linhas.append({'fonte': nome, **m})
        print(f"{nome:<46}{m['erro_lateral_medio_m']:>10.3f}{m['erro_lateral_max_m']:>10.3f}"
              f"{m['variacao_esterco_media_rad']:>10.4f}{m['progresso']:>10.2f}")
    salvar_csv(out_dir / 'ex6_tabela_demo.csv', linhas)
    return {'tabela': linhas}


def escrever_relatorio(out_dir, res, args):
    """Exercício 7: rascunho do relatório (hipóteses, parâmetros, resultados, falhas, próximos passos), com os números da execução."""
    L = []
    L.append('# Relatório: Pure Pursuit e classificador de trajetórias prototípicas\n')
    L.append('> Rascunho gerado automaticamente com os números desta execução. Os trechos [ESCREVER] são a interpretação da bolsista.\n')
    L.append('## 1. Hipóteses\n')
    L.append('- H1: com a rota correta, o Pure Pursuit segue o percurso com erro lateral pequeno; o lookahead muda o compromisso entre resposta e suavidade.')
    L.append('- H2: a 5 Hz, reconverter o plano ao frame atual quase não muda o erro; a diferença cresce com velocidade x intervalo entre planos; e o plano não pode ser mais curto que v x intervalo + lookahead.')
    L.append('- H3: a trajetória de um classificador de protótipos é suficiente para o controlador seguir a rota, com erro maior que o da rota correta.')
    L.append('- [ESCREVER: hipóteses próprias]\n')
    L.append('## 2. Parâmetros\n')
    L.append(f'- Veículo cinemático: entre-eixos {WHEELBASE} m, esterçamento máximo {MAX_STEER} rad (raio mínimo {WHEELBASE / np.tan(MAX_STEER):.2f} m).')
    L.append(f'- Controle a 20 Hz (dt = 0,05 s); replanejamento a {1 / args.plan_dt:g} Hz; velocidade de referência {args.vref:g} m/s; lookahead {args.lookahead:g} m.')
    L.append(f'- Lookaheads testados: {args.lookaheads}; velocidades: {args.velocidades}; raios de curva: {args.raios}.\n')
    L.append('## 3. Métricas e resultados\n')
    if 'ex1' in res:
        L.append('### Lookahead x velocidade (rota correta)\n')
        L.append('| v (m/s) | Ld (m) | erro médio (m) | erro máx. (m) | máx. após 4 s (m) | Δ esterçamento (rad) | progresso |')
        L.append('|---|---|---|---|---|---|---|')
        for l in res['ex1']['tabela']:
            L.append(f"| {l['velocidade_m_s']:g} | {l['lookahead_m']:g} | {l['erro_lateral_medio_m']:.3f} | {l['erro_lateral_max_m']:.3f} | "
                     f"{l['erro_lateral_max_apos_4s_m']:.3f} | {l['variacao_esterco_media_rad']:.4f} | {l['progresso']:.2f} |")
        L.append('\n[ESCREVER: o que mudou com o lookahead e com a velocidade? Por que o erro não é zero?]\n')
    if 'ex5' in res:
        L.append('### Replanejamento\n')
        L.append('| v (m/s) | modo | erro médio (m) | erro máx. (m) |')
        L.append('|---|---|---|---|')
        for l in res['ex5']['tabela']:
            L.append(f"| {l['velocidade_m_s']:g} | {l['modo']} | {l['erro_lateral_medio_m']:.3f} | {l['erro_lateral_max_m']:.3f} |")
        L.append('\n[ESCREVER: a hipótese H2 se confirmou?]\n')
    for chave, titulo in (('ex4_6_real', 'Fontes de trajetória, classificador REAL (replay)'), ('ex6_demo', 'Fontes de trajetória, versão didática')):
        if chave in res:
            L.append(f'### {titulo}\n')
            L.append('| fonte | erro médio (m) | erro máx. (m) | Δ esterçamento (rad) | progresso |')
            L.append('|---|---|---|---|---|')
            for l in res[chave]['tabela']:
                L.append(f"| {l['fonte']} | {l['erro_lateral_medio_m']:.3f} | {l['erro_lateral_max_m']:.3f} | "
                         f"{l['variacao_esterco_media_rad']:.4f} | {l['progresso']:.2f} |")
            L.append('')
    L.append('## 4. Casos de falha\n')
    if 'ex3' in res:
        L.append(f"- Limite físico do modelo: raio mínimo {res['ex3']['raio_minimo_teorico_m']:.2f} m. Maior raio em que cada configuração falha:")
        for k, v in res['ex3']['maior_raio_que_falha'].items():
            L.append(f"  - {k}: " + ('sem falhas na faixa testada' if v is None else f'raio {v:g} m'))
    L.append('- [ESCREVER: descreva um caso de falha com a figura correspondente e a causa provável (controlador, biblioteca ou predição).]\n')
    L.append('## 5. Próximos passos no CARLA\n')
    L.append('- Converter explicitamente convenções: y local à direita no projeto; esterçamento positivo à direita no CARLA; normalizar o esterçamento pelo limite físico do veículo.')
    L.append('- Usar o mesmo Pure Pursuit/PID e a mesma estratégia longitudinal em todas as fontes de trajetória.')
    L.append('- Calibrar entre-eixos, limite de esterçamento e lookahead (dependente da velocidade); tratar plano curto/ausente e trocas bruscas de plano.')
    L.append('- Medir no simulador: conclusão de rota, colisões, saídas de pista, infrações e latência.')
    (out_dir / 'relatorio_rascunho.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'\nExercício 7: rascunho do relatório em {out_dir / "relatorio_rascunho.md"}')


# --------------------------------------------------------------------------
# Autoteste (dados sintéticos; não precisa de modelos)
# --------------------------------------------------------------------------
def _lookahead_target_laco(local_path, lookahead):
    """Versão em laço do notebook, só para conferir a versão vetorizada."""
    P = np.asarray(local_path, dtype=float)
    if len(P) == 0:
        return None
    radius = max(float(lookahead), 1e-3)
    for a, b in zip(P[:-1], P[1:]):
        d = b - a
        A = float(d @ d)
        if A < 1e-12:
            continue
        B = 2 * float(a @ d)
        C = float(a @ a) - radius ** 2
        disc = B * B - 4 * A * C
        if disc < 0:
            continue
        for t in sorted(((-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A))):
            if 0 <= t <= 1:
                p = a + t * d
                if p[0] > 0:
                    return p
    ahead = P[P[:, 0] > 0]
    if len(ahead) == 0:
        return None
    return ahead[np.argmin(np.abs(np.linalg.norm(ahead, axis=1) - radius))]


def _dados_replay_sinteticos(H=20, passo=0.6, seed=0):
    """Rota 'real' sintética no formato do dataset: poses no mundo CARLA, tau no referencial do projeto (y à direita)."""
    rng = np.random.default_rng(seed)
    rota = make_turn_route(10.0, 90.0, 20.0, 'left')
    s = np.arange(0, rota.length, passo)
    idx = np.searchsorted(rota.s, s)
    P = rota.pts[np.clip(idx, 0, len(rota.pts) - 1)]
    tang = np.gradient(P, axis=0)
    yaw_m = np.arctan2(tang[:, 1], tang[:, 0])
    poses = np.column_stack([P[:, 0], -P[:, 1], -yaw_m])                    # -> mundo CARLA
    n = len(poses) - H
    tau = np.zeros((n, H, 2))
    for j in range(n):
        x, y, yaw = poses[j]
        c, sn = np.cos(yaw), np.sin(yaw)
        tau[j] = (poses[j + 1: j + 1 + H, :2] - np.array([x, y])) @ np.array([[c, sn], [-sn, c]]).T   # fórmula do dataset
    lib, _ = make_arc_prototypes(K=21, H=H, step_m=passo, kmax=0.2)
    protos = y_direita_para_esquerda(lib)                                     # biblioteca no referencial do projeto
    ade = np.linalg.norm(protos[None] - tau[:, None], axis=-1).mean(axis=2)
    logits = -ade / 0.15 + rng.normal(0, 0.4, ade.shape)
    reg = tau + rng.normal(0, 0.25, tau.shape) * np.linspace(0.2, 1, H)[None, :, None]
    return {'poses': poses[:n], 'tau': tau, 'logits': logits, 'prototypes': protos, 'reg': reg, 'rota': 0}


def autoteste(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    print('=== Autoteste ===')

    # 1) transformações do notebook e conversões de convenção
    pose0 = np.array([3.0, -1.0, np.deg2rad(25)])
    pts = np.array([[4., -0.2], [6., 0.8], [7., -0.3]])
    assert np.allclose(local_to_global(global_to_local(pts, pose0), pose0), pts)
    print('ok: global/local do notebook são inversas')
    X, Y, yaw = 12.0, -7.0, np.deg2rad(40)                                    # pose no mundo CARLA
    loc_proj = np.array([[1.0, 0.3], [4.0, -2.0], [6.0, 1.5]])                # x frente, y DIREITA
    c, s = np.cos(yaw), np.sin(yaw)
    mundo_carla = np.array([X, Y]) + loc_proj @ np.array([[c, s], [-s, c]])  # inversa da fórmula do dataset
    mundo_mat = local_to_global(y_direita_para_esquerda(loc_proj), pose_carla_para_matematica(X, Y, yaw))
    assert np.allclose(mundo_mat, np.column_stack([mundo_carla[:, 0], -mundo_carla[:, 1]]))
    print('ok: projeto (y à direita) -> notebook (y à esquerda) coincide com o mundo do CARLA espelhado')
    assert esterco_para_carla(+0.2, 0.55) < 0 < esterco_para_carla(-0.2, 0.55) and abs(esterco_para_carla(9, 0.55)) == 1
    print('ok: esterçamento + à esquerda vira steer - (direita positiva) e é limitado a [-1, 1]')

    # 2) Pure Pursuit: sinais e geometria
    assert pure_pursuit(np.array([[1, .1], [2, .5], [3, 1.]]))[0] > 0 > pure_pursuit(np.array([[1, -.1], [2, -.5], [3, -1.]]))[0]
    R = 20.0
    th = np.linspace(0, 1.0, 60)
    arco = np.column_stack([R * np.sin(th), R * (1 - np.cos(th))])
    steer, _ = pure_pursuit(arco, lookahead=4.0)
    assert abs(steer - np.arctan(WHEELBASE / R)) < 1e-3, (steer, np.arctan(WHEELBASE / R))
    print('ok: num arco de raio R, o Pure Pursuit comanda atan(L/R)')

    # 3) lookahead vetorizado == versão em laço do notebook
    for _ in range(200):
        n = rng.integers(2, 30)
        P = np.cumsum(rng.normal([0.5, 0], [0.3, 0.4], (n, 2)), axis=0)
        ld = float(rng.uniform(0.5, 6))
        a, b = lookahead_target(P, ld), _lookahead_target_laco(P, ld)
        assert (a is None and b is None) or np.allclose(a, b)
    print('ok: lookahead_target vetorizado coincide com a versão em laço (200 casos aleatórios)')

    # 4) cinemática: esterçamento constante -> círculo de raio L/tan(δ)
    st, delta = CarState(0, 0, 0, 3.0), 0.2
    cx, cy = 0.0, WHEELBASE / np.tan(delta)
    rs = []
    for _ in range(400):
        st = bicycle_step(st, delta, 0.0, 0.01)
        rs.append(np.hypot(st.x - cx, st.y - cy))
    assert abs(np.mean(rs) - cy) < 0.05 * cy
    print('ok: o modelo de bicicleta descreve o círculo de raio L/tan(δ)')

    # 5) limite físico: com Ld pequeno, segue bem acima de L/tan(δmax) e erra logo abaixo; Ld grande corta a curva antes
    r_min = WHEELBASE / np.tan(MAX_STEER)
    inicio = dict(lateral_offset=0.0, v0=3.0)

    def erro_curva(R, ld):
        m = control_metrics(simular(make_turn_route(R), None, lookahead=ld, vref=3.0, **inicio))
        assert m['completou']
        return m['erro_lateral_max_m']
    e_acima, e_abaixo = erro_curva(1.15 * r_min, 1.5), erro_curva(0.8 * r_min, 1.5)
    assert e_acima < 0.2 < 0.5 < e_abaixo, (e_acima, e_abaixo)
    print(f'ok: Ld = 1,5 m: erro {e_acima:.2f} m em R = {1.15 * r_min:.1f} m (acima do limite {r_min:.2f} m) '
          f'e {e_abaixo:.2f} m em R = {0.8 * r_min:.1f} m (abaixo)')
    assert erro_curva(10.0, 5.5) > 3 * erro_curva(10.0, 1.5)
    print('ok: com Ld = 5,5 m o controlador corta a curva de raio 10 m (erro maior que com Ld = 1,5 m)')

    # 6) replanejamento: a 5 Hz reconverter quase não muda nada; com planos velhos e velocidade alta ajuda;
    #    e um plano que acaba antes do próximo replanejamento é a falha dominante
    route = Route.from_points(create_reference_path())
    lib, _ = make_demo_prototypes()

    def erro_medio(v, plan_dt, reconv):
        sim = simular(route, plano_demo(route, lib), plan_dt=plan_dt, vref=v, reconverter=reconv)
        return control_metrics(sim)['erro_lateral_medio_m']
    assert abs(erro_medio(5, 0.2, True) - erro_medio(5, 0.2, False)) < 0.05
    print('ok: a 5 Hz, reconverter ou não praticamente não muda o erro (diferença < 0,05 m)')
    assert erro_medio(8, 1.0, False) > erro_medio(8, 1.0, True)
    print('ok: com v = 8 m/s e planos a 1 Hz, reconverter reduz o erro')
    assert erro_medio(5, 2.0, True) > 3 * erro_medio(5, 0.2, True)
    print('ok: com v = 5 m/s e planos a cada 2 s (plano de ~10 m acaba antes do próximo), o erro explode')

    # 7) pipeline completo, com dados sintéticos no formato do dataset (replay)
    d = _dados_replay_sinteticos()
    args = argparse.Namespace(
        velocidades=[2.0, 3.0], lookaheads=[2.0, 3.0], raios=[20.0, 8.0, 4.0], raios_figura=[10.0, 5.0, 3.5],
        limiar_falha=0.5, kmax_nova=0.25, velocidades_replan=[3.0], plan_intervalos=[0.05, 0.2, 1.0],
        vref=3.0, lookahead=3.0, plan_dt=0.2, M=5, lam=0.5)
    res = {'ex1': ex1_lookahead_velocidade(args, out_dir), 'ex2': ex2_ponto_alvo(args, out_dir),
           'ex3': ex3_curva_acentuada(args, out_dir), 'ex5': ex5_replanejamento(args, out_dir),
           'ex6_demo': ex6_tabela_demo(args, out_dir), 'ex4_6_real': ex4_6_replay(d, args, out_dir, 'sintetico')}
    tab = {l['fonte']: l for l in res['ex4_6_real']['tabela']}
    oraculo = tab['rota correta (oráculo)']
    top1 = tab['protótipo top-1 (classificador real)']
    assert oraculo['completou'] and top1['completou'] and top1['erro_lateral_max_m'] < 1.5
    print('ok: replay sintético: rota correta e top-1 completam a rota com erro lateral baixo')
    escrever_relatorio(out_dir, res, args)
    print(f'\nAutoteste concluído. Saídas de exemplo em {out_dir}/')


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default='figures/pure_pursuit')
    p.add_argument('--lookaheads', type=float, nargs='+', default=[1.0, 2.0, 3.0, 5.0])
    p.add_argument('--velocidades', type=float, nargs='+', default=[2.0, 3.0, 5.0])
    p.add_argument('--raios', type=float, nargs='+', default=[30, 20, 15, 10, 8, 6, 5, 4, 3.5, 3])
    p.add_argument('--raios-figura', type=float, nargs=3, default=[10, 5, 3.5])
    p.add_argument('--kmax-nova', type=float, default=0.25, help='curvatura máxima da nova biblioteca de arcos (1/m)')
    p.add_argument('--limiar-falha', type=float, default=0.5, help='erro lateral máximo (m) acima do qual a curva conta como não seguida')
    p.add_argument('--plan-intervalos', type=float, nargs='+', default=[0.05, 0.2, 0.5, 1.0, 2.0])
    p.add_argument('--velocidades-replan', type=float, nargs='+', default=[3.0, 5.0])
    p.add_argument('--vref', type=float, default=3.0)
    p.add_argument('--lookahead', type=float, default=3.0)
    p.add_argument('--plan-dt', type=float, default=0.2, help='intervalo de replanejamento (s); o controle roda a 0,05 s')
    p.add_argument('--M', type=int, default=5)
    p.add_argument('--lam', type=float, default=0.5, help='λ do "top-1 + offset da regressão"')
    p.add_argument('--dataset', default='real_trajectory_dataset.npz')
    p.add_argument('--classifier-ckpt', default='figures/classificador_prototipos/classificador_prototipos.pth')
    p.add_argument('--regressor-ckpt', default='figures/baseline_regressao/baseline_regressao_bev.pth')
    p.add_argument('--rota-replay', type=int, default=None, help='rota do dataset para o replay (padrão: 1ª rota de validação do classificador)')
    p.add_argument('--sem-modelos', action='store_true', help='pula os exercícios 4 e 6 com modelos reais')
    p.add_argument('--autoteste', action='store_true')
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.autoteste:
        autoteste(out_dir / '_autoteste')
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {'ex1': ex1_lookahead_velocidade(args, out_dir), 'ex2': ex2_ponto_alvo(args, out_dir),
           'ex3': ex3_curva_acentuada(args, out_dir), 'ex5': ex5_replanejamento(args, out_dir),
           'ex6_demo': ex6_tabela_demo(args, out_dir)}
    if not args.sem_modelos:
        real = carregar_replay_real(args)
        if real is not None:
            res['ex4_6_real'] = ex4_6_replay(real, args, out_dir, f'rota{real["rota"]:02d}')
    escrever_relatorio(out_dir, res, args)
    with open(out_dir / 'metricas.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=_json_default)
    print(f'\nArquivos em {out_dir}/ (ex1_*, ex2_*, ex3_*, ex4_6_*, ex5_*, ex6_demo, relatorio_rascunho.md, metricas.json)')


if __name__ == '__main__':
    main()