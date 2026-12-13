"""
Agente "classificador top-1 + Pure Pursuit".

    BEV + comando  ->  classificador (K protótipos do k-means)  ->  protótipo top-1
                   ->  Pure Pursuit (Ld fixo) segue esse protótipo  ->  steer

O protótipo ja vem no referencial do carro (x = frente, y = DIREITA, em metros),
o mesmo do CARLA e do meu PurePursuitController. Por isso o carro fica na origem,
com yaw 0, e nenhuma conversao de eixos e necessaria. A velocidade continua
sendo a do especialista (PID longitudinal do ConstantSpeedAgent): so a DIRECAO
passa a vir da rede.

Uso no CARLA: rodar_classificador_pp.py (usa esta classe).

Checagem OFFLINE (sem CARLA), com os dados que voce ja coletou:
    # um quadro: compara o steer gravado do especialista, o Pure Pursuit sobre a
    # trajetoria REAL futura e o Pure Pursuit sobre o top-1 da rede
    python agente_prototipo_pp.py --exp pid --rota 3 --t 150
    # varre o episodio inteiro e resume o erro de direcao
    python agente_prototipo_pp.py --exp pid --rota 3 --varrer
"""
import argparse
from pathlib import Path

import numpy as np

from carla_gym.core.task_actor.scenario_actor.agents.utils.pure_pursuit import PurePursuitController

DEFAULT_CKPT = 'figures/classificador_prototipos/classificador_prototipos.pth'


# --------------------------------------------------------------------------
# Classificador (PyTorch so e importado aqui dentro)
# --------------------------------------------------------------------------
class PrototypeClassifier(object):
    """Carrega o classificador_prototipos.pth e devolve os M protótipos mais provaveis."""

    def __init__(self, ckpt_path, device=None):
        import torch
        from classificador_prototipos_topm import BEVPrototypeClassifier
        from baseline_regressao_direta import COMMAND_TO_IDX

        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f'{ckpt_path} nao existe. Treine antes: python classificador_prototipos_topm.py')
        self._torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.prototypes = np.asarray(ckpt['prototypes'], dtype=np.float32)       # (K, H, 2)
        self.K, self.H = len(self.prototypes), int(ckpt['H'])
        self.bev_size = int(ckpt.get('bev_size', 192))
        self.command_to_idx = {int(k): int(v) for k, v in ckpt.get('command_to_idx', COMMAND_TO_IDX).items()}
        self.model = BEVPrototypeClassifier(self.K).to(self.device)
        self.model.load_state_dict(ckpt['state_dict'])
        self.model.eval()

    def predict(self, bev_chw, command, top_m=1):
        """
        bev_chw: BEV como sai do ambiente (C, H, W), valores 0..255 (usa so os 3 primeiros canais,
                 exatamente o que o data_collect.py grava em birdview_masks/*.png).
        command: valor do RoadOption (1 LEFT, 2 RIGHT, 3 STRAIGHT, 4 LANEFOLLOW, ...).
        Devolve dict com 'ids' (M,), 'probs' (M,) e 'prototypes' (M, H, 2).
        """
        import cv2
        from classificador_prototipos_topm import predict_logits, softmax_np

        hwc = np.transpose(np.asarray(bev_chw)[:3], (1, 2, 0)).astype(np.uint8)
        S = self.bev_size
        if hwc.shape[0] != S or hwc.shape[1] != S:   # mesmo redimensionamento do treino
            hwc = cv2.resize(np.ascontiguousarray(hwc), (S, S), interpolation=cv2.INTER_NEAREST)
        x = self._torch.from_numpy(np.ascontiguousarray(np.transpose(hwc, (2, 0, 1))))[None]   # uint8 (1,3,S,S)
        cmd = self._torch.tensor([self.command_to_idx[int(command)]])
        probs = softmax_np(predict_logits(self.model, x, cmd, self.device))[0]
        ordem = np.argsort(-probs)[:top_m]
        return {'ids': ordem, 'probs': probs[ordem], 'prototypes': self.prototypes[ordem]}


# --------------------------------------------------------------------------
# Pure Pursuit sobre um protótipo
# --------------------------------------------------------------------------
def extend_path(path, min_length, max_extra=40):
    """
    Se o caminho for mais curto que `min_length` (protótipo de baixa velocidade, p.ex. na
    largada), prolonga em linha reta na direcao final ate o Pure Pursuit ter onde
    mirar. Sem isso, o ponto-alvo ficaria muito perto e o steer dispararia.
    """
    path = np.asarray(path, dtype=float)
    if len(path) == 0 or np.hypot(*path[-1]) >= min_length:
        return path
    chord = path[-1] - path[max(0, len(path) - 3)]
    n = np.hypot(*chord)
    direcao = chord / n if n >= 0.2 else np.array([1.0, 0.0])
    passo = max(float(np.mean(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.5, 0.25)
    extra, p = [], path[-1].copy()
    for _ in range(max_extra):
        p = p + direcao * passo
        extra.append(p.copy())
        if np.hypot(*p) >= min_length:
            break
    return np.vstack([path, extra])


def steer_from_path(controller, local_path, extend=True):
    """Steer normalizado [-1, 1] para seguir um caminho local (N, 2), carro na origem, yaw 0."""
    path = np.asarray(local_path, dtype=float)
    if extend:
        path = extend_path(path, 1.3 * controller.lookahead_distance)
    return controller.compute_steer(path, (0.0, 0.0), 0.0)


# --------------------------------------------------------------------------
# Agente
# --------------------------------------------------------------------------
class PrototypePursuitAgent(object):
    def __init__(self, ego_vehicle, classifier, lookahead_distance=5.0, target_speed=6.0,
                 speed_agent=None, extend_short=True):
        """
        ego_vehicle: TaskVehicle do 'hero' (env.env._ev_handler.ego_vehicles['hero'])
        classifier:  PrototypeClassifier (ou qualquer objeto com .predict(bev, command, top_m))
        speed_agent: opcional; por padrao um ConstantSpeedAgent so para a velocidade
        """
        self._ego = ego_vehicle
        self.classifier = classifier
        self.extend_short = extend_short
        self.controller = PurePursuitController(lookahead_distance=lookahead_distance)
        if ego_vehicle is not None:
            self.controller.configure_from_vehicle(ego_vehicle.vehicle)
        if speed_agent is None:
            from carla_gym.core.task_actor.scenario_actor.agents.constant_speed_agent import ConstantSpeedAgent
            speed_agent = ConstantSpeedAgent(ego_vehicle, None, target_speed)
        self._speed_agent = speed_agent
        self.last = None   # ultima predicao: id, prob, protótipo, ponto-alvo (para registrar/depurar)

    def set_lookahead_distance(self, ld):
        self.controller.set_lookahead_distance(ld)

    def _current_command(self):
        route_plan = self._ego.route_plan
        return route_plan[0][1].value if len(route_plan) > 0 else 4   # igual ao data_collect.py

    def get_action(self, obs):
        """Devolve [aceleracao, steer]: aceleracao do especialista, steer do Pure Pursuit sobre o top-1."""
        base = self._speed_agent.get_action()
        command = self._current_command() if self._ego is not None else 4
        pred = self.classifier.predict(obs['birdview'], command, top_m=1)
        proto = np.asarray(pred['prototypes'][0], dtype=float)
        steer = steer_from_path(self.controller, proto, self.extend_short)
        self.last = {'id': int(pred['ids'][0]), 'prob': float(pred['probs'][0]), 'prototype': proto,
                     'target': self.controller.last_target_xy, 'command': int(command)}
        return np.array([base[0], steer], dtype=np.float64)


# --------------------------------------------------------------------------
# Checagem offline (sem CARLA)
# --------------------------------------------------------------------------
def _carregar_quadro(ep, ep_dir, t):
    from PIL import Image
    bev = np.array(Image.open(ep_dir / 'birdview_masks' / f'{t:04d}_00.png').convert('RGB'))
    command = int(np.asarray(ep['command'][t]).reshape(-1)[0])
    return np.transpose(bev, (2, 0, 1)), command


def checagem_offline(args):
    from extracao_trajetorias import load_episode, extract_future_trajectory
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ep_dir = Path(args.dataset) / args.exp / f'route_{args.rota:02d}' / f'ep_{args.ep:02d}'
    ep = load_episode(ep_dir)
    clf = PrototypeClassifier(args.ckpt)
    pp = PurePursuitController(lookahead_distance=args.ld, wheelbase=args.wheelbase,
                               max_steer_angle_deg=args.max_steer)
    n = len(ep['pose'])
    out_dir = Path(args.saida)
    out_dir.mkdir(parents=True, exist_ok=True)

    def avaliar(t):
        bev, cmd = _carregar_quadro(ep, ep_dir, t)
        tau = extract_future_trajectory(ep['pose'], t, H=clf.H, stride=args.stride)
        if tau is None:
            return None
        pred = clf.predict(bev, cmd, top_m=1)
        proto = pred['prototypes'][0]
        return {'t': t, 'cmd': cmd, 'bev': bev, 'tau': tau, 'proto': proto, 'id': int(pred['ids'][0]),
                'prob': float(pred['probs'][0]),
                'steer_exp': float(ep['actions'][t][1]),
                'steer_real': steer_from_path(pp, tau),
                'steer_top1': steer_from_path(pp, proto)}

    if not args.varrer:
        r = avaliar(args.t)
        if r is None:
            raise SystemExit(f't={args.t} nao tem {clf.H} passos futuros nesta rota ({n} passos).')
        print(f"rota {args.rota}, t={r['t']}, comando={r['cmd']} | top-1: protótipo {r['id']} (p={r['prob']:.2f})")
        print(f"  steer gravado do especialista (PID)     : {r['steer_exp']:+.3f}")
        print(f"  Pure Pursuit sobre a trajetoria REAL    : {r['steer_real']:+.3f}")
        print(f"  Pure Pursuit sobre o top-1 da rede      : {r['steer_top1']:+.3f}")
        from figuras_trajetorias_futuras import local_to_bev_pixels
        fig, ax = plt.subplots(figsize=(5, 5))
        img = np.transpose(r['bev'], (1, 2, 0))
        ax.imshow(img)
        h, w = img.shape[:2]
        for pts, cor, rot in ((r['tau'], 'cyan', 'real'), (r['proto'], 'red', f"top-1 (p={r['prob']:.2f})")):
            c, l = local_to_bev_pixels(pts, w, h)
            ax.plot(c, l, '-o', color=cor, markersize=3, label=rot)
        ax.legend(fontsize=7)
        ax.set_title(f"{args.exp} route_{args.rota:02d} t={args.t} | steer exp {r['steer_exp']:+.2f} "
                     f"real {r['steer_real']:+.2f} top1 {r['steer_top1']:+.2f}", fontsize=8)
        ax.axis('off')
        destino = out_dir / f"offline_{args.exp}_route{args.rota:02d}_t{args.t:04d}.png"
        fig.savefig(destino, dpi=130, bbox_inches='tight')
        print('  figura:', destino)
        return

    resultados = [r for r in (avaliar(t) for t in range(0, n, args.passo)) if r is not None]
    exp_ = np.array([r['steer_exp'] for r in resultados])
    real = np.array([r['steer_real'] for r in resultados])
    top1 = np.array([r['steer_top1'] for r in resultados])
    ts = np.array([r['t'] for r in resultados])
    print(f'{len(resultados)} quadros avaliados (rota {args.rota}, de {args.passo} em {args.passo})')
    print(f'  |PP(real)  - especialista| medio: {np.abs(real - exp_).mean():.3f}   (calibra o Pure Pursuit: deve ser pequeno)')
    print(f'  |PP(top-1) - especialista| medio: {np.abs(top1 - exp_).mean():.3f}   (quanto a rede se afasta)')
    print(f'  |PP(top-1) - PP(real)|     medio: {np.abs(top1 - real).mean():.3f}')
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(ts, exp_, label='especialista (gravado)', color='gray')
    ax.plot(ts, real, label='Pure Pursuit na trajetoria real', color='tab:blue')
    ax.plot(ts, top1, label='Pure Pursuit no top-1 da rede', color='tab:red')
    ax.set_xlabel('quadro')
    ax.set_ylabel('steer [-1, 1]')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    destino = out_dir / f'varredura_{args.exp}_route{args.rota:02d}.png'
    fig.savefig(destino, dpi=130, bbox_inches='tight')
    print('  figura:', destino)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', default=DEFAULT_CKPT)
    p.add_argument('--dataset', default='gail_experts')
    p.add_argument('--exp', default='pid', help='pasta dentro de gail_experts/')
    p.add_argument('--rota', type=int, default=0)
    p.add_argument('--ep', type=int, default=0)
    p.add_argument('--t', type=int, default=150)
    p.add_argument('--varrer', action='store_true', help='avalia o episodio inteiro')
    p.add_argument('--passo', type=int, default=10, help='de quantos em quantos quadros varrer')
    p.add_argument('--ld', type=float, default=5.0)
    p.add_argument('--stride', type=int, default=1, help='o mesmo stride usado ao gerar o .npz')
    p.add_argument('--wheelbase', type=float, default=2.85)
    p.add_argument('--max-steer', type=float, default=70.0, help='angulo maximo da roda (graus) que equivale a steer=1')
    p.add_argument('--saida', default='figures/agente_prototipo_pp')
    checagem_offline(p.parse_args())


if __name__ == '__main__':
    main()