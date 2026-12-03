"""Compara rota de referência e protótipo top-1 no CARLA, em malha fechada.

Com um servidor CARLA dedicado ao ensaio, rode ``python evaluate_trajectory_pure_pursuit.py``.
Use ``--help`` para escolher as rotas, o checkpoint e o diretório de saída.
"""

import argparse
import csv
import json
from pathlib import Path

import carla
import matplotlib
import numpy as np

from carla_gym.core.task_actor.common.task_vehicle import TaskVehicle
from carla_gym.core.task_actor.scenario_actor.agents.utils.local_planner import LocalPlanner
from carla_gym.utils.config_utils import parse_routes_file


ROOT = Path(__file__).resolve().parent
ROUTE_DIR = ROOT / 'carla_gym/envs/scenario_descriptions/LeaderBoard/Town01'
CHECKPOINT = ROOT / 'figures/classificador_prototipos/classificador_prototipos.pth'
DT = 0.1  # mesmo passo da coleta de demonstrações
PLAN_EVERY = 2  # predição a 5 Hz, controle a 10 Hz
ARRIVAL_DISTANCE = 5.0  # mesmo limiar do ConstantSpeedAgent


def local_to_world(points, position, yaw):
    """Trajetória em metros, com x para frente e y para a direita (CARLA)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + position


class PrototypeClassifier:
    def __init__(self, checkpoint, device):
        import torch

        from baseline_regressao_direta import COMMAND_TO_IDX
        from classificador_prototipos_topm import BEVPrototypeClassifier, predict_logits

        if device == 'cpu':
            torch.set_num_threads(1)  # inferência de uma BEV por vez
        data = torch.load(checkpoint, map_location='cpu', weights_only=False)
        self.prototypes = np.asarray(data['prototypes'], dtype=np.float32)
        if (self.prototypes.shape != (int(data['K']), int(data['H']), 2)
                or not self.prototypes.size or not np.isfinite(self.prototypes).all()):
            raise ValueError('O checkpoint deve conter protótipos finitos no formato (K, H, 2).')
        self.command_to_idx = data.get('command_to_idx', COMMAND_TO_IDX)
        self.bev_size = int(data.get('bev_size', 192))
        self.model = BEVPrototypeClassifier(len(self.prototypes)).to(device)
        self.model.load_state_dict(data['state_dict'])
        self.device = device
        self.torch = torch
        self.predict_logits = predict_logits

    def predict(self, masks, command):
        if masks.shape[1:] != (self.bev_size, self.bev_size):
            import cv2

            size = (self.bev_size, self.bev_size)
            masks = np.stack([cv2.resize(channel, size, interpolation=cv2.INTER_NEAREST)
                              for channel in masks])
        bev = self.torch.from_numpy(np.ascontiguousarray(masks))[None]
        cmd = self.torch.tensor([self.command_to_idx[command]], dtype=self.torch.long)
        logits = self.predict_logits(self.model, bev, cmd, self.device)[0]
        if not np.isfinite(logits).all():
            raise ValueError('O classificador retornou logits não finitos.')
        index = int(np.argmax(logits))
        return index, self.prototypes[index]


class PrototypePlanner(LocalPlanner):
    """Usa o PID longitudinal do LocalPlanner e troca a origem do alvo lateral."""

    world_plan = None
    short_plan = False

    def _pure_pursuit_steer(self, route_plan, actor_transform):
        position = xy(actor_transform.location)
        yaw = np.deg2rad(actor_transform.rotation.yaw)
        relative = self.world_plan - position
        ahead = relative @ np.array([np.cos(yaw), np.sin(yaw)]) > 1e-3
        points = self.world_plan[ahead]
        self.short_plan = not np.any(np.linalg.norm(points - position, axis=1)
                                     >= self.pure_pursuit.lookahead_distance)
        return self.pure_pursuit.compute_steer(points, position, yaw)


def xy(location):
    return np.array([location.x, location.y])


def project_on_route(position, route, segments, lengths, distance):
    """Progresso e erro lateral medidos pela projeção sobre a polilinha."""
    fraction = np.clip(np.sum((position - route[:-1]) * segments, axis=1)
                       / np.maximum(lengths ** 2, 1e-10), 0.0, 1.0)
    errors = np.linalg.norm(position - route[:-1] - fraction[:, None] * segments, axis=1)
    i = int(np.argmin(errors))
    return float(distance[i] + fraction[i] * lengths[i]), float(errors[i])


def run_route(world, blueprint, transforms, route_id, mode, args, classifier):
    start = transforms[0]
    spawn = carla.Transform(start.location + carla.Location(z=0.5), start.rotation)
    vehicle = world.spawn_actor(blueprint, spawn)
    task = None
    try:
        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        for _ in range(10):
            world.tick()
        task = TaskVehicle(vehicle, transforms[1:], [], endless=False)
        route = np.array([xy(wp.transform.location) for wp, _ in task.route_plan])
        segments = np.diff(route, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        distance = np.r_[0.0, np.cumsum(lengths)]
        if distance[-1] <= ARRIVAL_DISTANCE:
            raise ValueError(f'Rota {route_id} curta demais para o critério de chegada.')

        planner_type = PrototypePlanner if mode == 'top1' else LocalPlanner
        planner = planner_type(target_speed=args.speed, lateral_controller='pure_pursuit',
                               lookahead_distance=args.lookahead, vehicle=vehicle)
        birdview = None
        if mode == 'top1':
            from carla_gym.core.obs_manager.birdview.chauffeurnet import ObsManager
            from data_collect import obs_configs

            birdview = ObsManager(obs_configs['hero']['birdview'])
            birdview.attach_ego_vehicle(task)

        initial = world.get_snapshot()
        start_time = initial.timestamp.elapsed_seconds
        samples, commands, plans = [], [], []
        prototype_id = None
        short_steps = 0
        max_steps = int(np.ceil(args.max_seconds / DT))
        reason = 'tempo_limite'
        for step in range(max_steps + 1):
            pose = vehicle.get_transform()
            position = xy(pose.location)
            progress, error = project_on_route(position, route, segments, lengths, distance)
            distance_to_goal = pose.location.distance(task.dest_transform.location)
            velocity = vehicle.get_velocity()
            speed = velocity.length()
            timestamp = world.get_snapshot().timestamp
            collision = task.criteria_collision.tick(vehicle, {
                'relative_simulation_time': timestamp.elapsed_seconds - start_time,
                'start_frame': initial.frame, 'start_simulation_time': start_time,
            })
            row = dict(rota=route_id, modo=mode, tempo_s=step * DT, x_m=position[0],
                       y_m=position[1], progresso_m=progress, erro_lateral_m=error,
                       velocidade_m_s=speed, steer=None, prototipo=prototype_id, plano_curto=None)
            samples.append(row)
            if collision is not None:
                reason = 'colisao'
                break
            if distance_to_goal < ARRIVAL_DISTANCE:
                reason = 'chegada'
                break
            if step == max_steps:
                break

            task._truncate_global_route_till_local_target()
            if birdview is not None and step % PLAN_EVERY == 0:
                masks = birdview.get_observation()['masks']
                command = task.route_plan[0][1].value  # mesmo campo gravado pelo data_collect
                prototype_id, local_plan = classifier.predict(masks, command)
                planner.world_plan = local_to_world(local_plan, position, np.deg2rad(pose.rotation.yaw))
                plans.append((step * DT, command, prototype_id, local_plan, planner.world_plan))
            forward_speed = velocity.dot(pose.get_forward_vector())
            throttle, steer, brake = planner.run_step(task.route_plan, pose, forward_speed)
            if birdview is not None:
                row.update(prototipo=prototype_id, plano_curto=planner.short_plan)
                if planner.pure_pursuit.last_target_xy is None:
                    reason = 'sem_plano_a_frente'
                    break
                short_steps += int(planner.short_plan)
            row['steer'] = steer
            commands.append(steer)
            vehicle.apply_control(carla.VehicleControl(throttle=float(throttle), steer=float(steer),
                                                       brake=float(brake)))
            world.tick()

        vehicle.apply_control(carla.VehicleControl(brake=1.0))
        errors = [row['erro_lateral_m'] for row in samples]
        metrics = dict(rota=route_id, modo=mode, resultado=reason, duracao_s=samples[-1]['tempo_s'],
                       comprimento_referencia_m=distance[-1], distancia_final_m=distance_to_goal,
                       progresso_max_pct=100.0 * max(row['progresso_m'] for row in samples) / distance[-1],
                       erro_medio_m=np.mean(errors), erro_max_m=np.max(errors),
                       velocidade_media_m_s=np.mean([row['velocidade_m_s'] for row in samples]),
                       variacao_media_steer=np.abs(np.diff(commands)).mean() if len(commands) > 1 else 0.0,
                       colisoes=int(reason == 'colisao'), lookahead_m=args.lookahead,
                       velocidade_alvo_m_s=args.speed, replanejamentos=len(plans),
                       passos_plano_curto=short_steps, passos_controle=len(commands))
        print(f'Rota {route_id} | {mode} | {reason} | progresso {metrics["progresso_max_pct"]:.1f}% '
              f'| erro médio {metrics["erro_medio_m"]:.2f} m', flush=True)
        return route, samples, metrics, plans
    finally:
        if task is None:
            vehicle.destroy()
        else:
            task.clean()
        world.tick()


def write_csv(path, rows, fieldnames=None):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames or rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_results(out_dir, results):
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / 'metricas.csv', [metrics for _, _, metrics, _ in results])
    write_csv(out_dir / 'trajetorias.csv', [row for _, samples, _, _ in results for row in samples])
    fields = ['rota', 'tempo_predicao_s', 'comando', 'prototipo', 'ponto',
              'x_local_m', 'y_local_m', 'x_mundo_m', 'y_mundo_m']
    write_csv(out_dir / 'predicoes_top1.csv', (
        dict(zip(fields, (metrics['rota'], time, command, prototype, index, *local, *world)))
        for _, _, metrics, plans in results
        for time, command, prototype, local_plan, world_plan in plans
        for index, (local, world) in enumerate(zip(local_plan, world_plan), start=1)
    ), fields)
    by_route = {}
    for route, samples, metrics, plans in results:
        by_route.setdefault(metrics['rota'], []).append((route, samples, metrics, plans))
    fig, axes = plt.subplots(len(by_route), 2, squeeze=False, layout='constrained',
                            figsize=(11, 3.8 * len(by_route)))
    labels = {'reference': 'Pure Pursuit com rota', 'top1': 'Pure Pursuit com top-1'}
    for (route_id, runs), (map_ax, error_ax) in zip(by_route.items(), axes):
        route = runs[0][0]
        origin = route[0]
        map_ax.plot(*(route - origin).T, '--', color='0.25', label='Rota de referência', zorder=3)
        for _, samples, metrics, plans in runs:
            path = np.array([[row['x_m'], row['y_m']] for row in samples])
            label = labels[metrics['modo']]
            map_ax.plot(*(path - origin).T, label=label)
            error_ax.plot([row['tempo_s'] for row in samples],
                          [row['erro_lateral_m'] for row in samples], label=label)
            if plans:
                # O CSV preserva todas as predições. No mapa, espaçar os instantes
                # deixa visível a geometria de cada protótipo escolhido.
                selected = np.linspace(0, len(plans) - 1, min(len(plans), 7), dtype=int)
                for i, index in enumerate(selected):
                    world_plan = plans[index][4]
                    map_ax.plot(*(world_plan - origin).T, color='#8042A6', linestyle=':',
                                marker='.', markersize=2.5, alpha=0.8,
                                label=f'Top-1 previsto ({len(selected)} instantes)' if i == 0 else '_nolegend_')
        map_ax.set(title=f'Rota {route_id} · vista superior', aspect='equal',
                   xlabel='X relativo ao início (m)', ylabel='Y relativo ao início (m)')
        map_ax.invert_yaxis()
        error_ax.set(title=f'Rota {route_id} · erro lateral', xlabel='Tempo (s)', ylabel='Distância à rota (m)')
        for ax in (map_ax, error_ax):
            ax.grid(alpha=0.2)
        handles, legend_labels = map_ax.get_legend_handles_labels()
        error_ax.legend(handles, legend_labels, fontsize=8)
    fig.savefig(out_dir / 'referencia_vs_percorrida.png', dpi=160)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--mode', choices=['reference', 'top1', 'both'], default='both')
    parser.add_argument('--routes', type=int, nargs='+', default=[0, 3])
    parser.add_argument('--waypoints', type=int, default=3,
                        help='número de pontos iniciais do XML por rota (0 usa a rota inteira)')
    parser.add_argument('--lookahead', type=float, default=3.0, help='distância do Pure Pursuit em metros')
    parser.add_argument('--speed', type=float, default=6.0, help='velocidade nominal em m/s')
    parser.add_argument('--max-seconds', type=float, default=65.0, help='limite de tempo simulado por corrida')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT,
                        help='checkpoint local confiável do classificador com seus protótipos')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, help='porta RPC do CARLA (padrão: config.json)')
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'outputs/trajectory_pure_pursuit')
    args = parser.parse_args()
    if args.waypoints != 0 and args.waypoints < 2:
        parser.error('--waypoints precisa ser 0 ou pelo menos 2')
    parameters = [args.lookahead, args.speed, args.max_seconds]
    if not all(np.isfinite(value) and value > 0 for value in parameters):
        parser.error('--lookahead, --speed e --max-seconds precisam ser positivos e finitos')
    if args.mode != 'reference' and not args.checkpoint.is_file():
        parser.error(f'checkpoint do classificador não encontrado: {args.checkpoint}')
    return args


def main():
    args = parse_args()
    routes = parse_routes_file(ROUTE_DIR / 'routes.xml')
    missing = sorted(set(args.routes) - routes.keys())
    if missing:
        raise SystemExit(f'Rotas ausentes em Town01: {missing}')
    modes = ('reference', 'top1') if args.mode == 'both' else (args.mode,)
    classifier = PrototypeClassifier(args.checkpoint, args.device) if 'top1' in modes else None
    port = args.port if args.port is not None else json.loads((ROOT / 'config.json').read_text())['port']
    client = carla.Client(args.host, port)
    client.set_timeout(45.0)
    world = client.get_world()
    if world.get_map().name.rsplit('/', 1)[-1] != 'Town01':
        world = client.load_world('Town01')

    original_settings = world.get_settings()
    original_weather = world.get_weather()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = DT
    settings.no_rendering_mode = True
    results = []
    try:
        world.apply_settings(settings)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        if classifier is not None:
            from carla_gym.utils.traffic_light import TrafficLightHandler

            TrafficLightHandler.reset(world)
        model = json.loads((ROUTE_DIR / 'actors.json').read_text())['ego_vehicles']['hero']['model']
        blueprint = world.get_blueprint_library().find(model)
        for route_id in dict.fromkeys(args.routes):
            transforms = routes[route_id]['ego_vehicles']['hero'][:args.waypoints or None]
            for mode in modes:
                results.append(run_route(world, blueprint, transforms, route_id, mode, args, classifier))
    finally:
        try:
            world.set_weather(original_weather)
        finally:
            world.apply_settings(original_settings)
    save_results(args.out_dir, results)
    print(f'Resultados em {args.out_dir}')


if __name__ == '__main__':
    main()
