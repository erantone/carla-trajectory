"""
Roda no CARLA, em MALHA FECHADA, o agente "classificador top-1 + Pure Pursuit"
(agente_prototipo_pp.py) e grava os dados no MESMO formato do data_collect.py, em
gail_experts/<experimento>/route_XX/ep_YY/, para comparar com o especialista
(pid, pure_pursuit_ld5, ...) com gerar_video_trajetorias.py.

Alem do formato padrao, cada episodio ganha as colunas pred_id, pred_prob e
pred_proto (protótipo top-1 de cada quadro, no referencial do carro) e um
resultado.json com o motivo do fim do episodio.

Uso (CARLA ligado, como no data_collect.py):
    python rodar_classificador_pp.py --ckpt figures/classificador_prototipos/classificador_prototipos.pth --ld 5
    python rodar_classificador_pp.py --routes 0 1 2 --ld 4
    python rodar_classificador_pp.py --out top1_pp_teste --max-passos 600

Fim do episodio: rota completa, `done` do ambiente (colisao, bloqueio, desvio lateral
> 3,5 m da rota), carro parado por muito tempo, --max-passos, ou VOCE pular a rota:

    Ctrl+C uma vez  -> encerra a rota atual (salva o que foi gravado) e segue para a proxima
    Ctrl+C duas vezes em ate 2 s -> encerra a coleta inteira

Rotas cuja pasta ja existe sao puladas (permite retomar uma coleta interrompida).
"""
import argparse
import json
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tqdm
from PIL import Image

from carla_gym.envs import LeaderboardEnv
from rl_birdview_wrapper import RlBirdviewWrapper
from data_collect import obs_configs, reward_configs, terminal_configs, env_configs
from agente_prototipo_pp import PrototypeClassifier, PrototypePursuitAgent, DEFAULT_CKPT

# ---------------------------------------------------------------------------
# Configuracao (pode ser sobrescrita pela linha de comando)
# ---------------------------------------------------------------------------
LOOKAHEAD_DISTANCE = 5.0     # Ld fixo do Pure Pursuit, em metros
TARGET_SPEED = 6.0           # velocidade-alvo do PID longitudinal (m/s)
MAX_PASSOS = 4000            # 400 s a 10 Hz
PARADO_SEGUNDOS = 30.0       # carro quase parado por tanto tempo encerra a rota
# ---------------------------------------------------------------------------

_estado = {'pular': False, 'abortar': False, 'ultimo': 0.0}


def _sigint(signum, frame):
    # So sinaliza (nunca levanta excecao no meio de uma chamada do CARLA): o laco confere a flag a cada passo.
    agora = time.time()
    if agora - _estado['ultimo'] < 2.0:
        _estado['abortar'] = _estado['pular'] = True
        print('\n[Ctrl+C x2] salvando a rota atual e encerrando a coleta...')
        return
    _estado['ultimo'] = agora
    _estado['pular'] = True
    print('\n[Ctrl+C] encerrando a rota atual no proximo passo... (Ctrl+C de novo em 2 s encerra tudo)')


def salvar_imagem(arr_chw, caminho):
    Image.fromarray(np.transpose(arr_chw, [1, 2, 0]).astype(np.uint8)).save(caminho)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', default=DEFAULT_CKPT, help='classificador_prototipos.pth treinado')
    p.add_argument('--ld', type=float, default=LOOKAHEAD_DISTANCE)
    p.add_argument('--speed', type=float, default=TARGET_SPEED)
    p.add_argument('--routes', type=int, nargs='*', default=list(range(10)))
    p.add_argument('--out', default=None, help="subpasta em gail_experts/ (padrao: 'top1_pp_ld<Ld>')")
    p.add_argument('--max-passos', type=int, default=MAX_PASSOS)
    p.add_argument('--parado-s', type=float, default=PARADO_SEGUNDOS)
    p.add_argument('--sem-cameras', action='store_true', help='nao salva central/left/right_rgb (so o BEV)')
    args = p.parse_args()

    exp_name = args.out or 'top1_pp_ld%g' % args.ld
    clf = PrototypeClassifier(args.ckpt)
    print(f'Classificador: K={clf.K} protótipos, H={clf.H}, BEV {clf.bev_size}px, dispositivo={clf.device}')

    cfg = json.load(open('config.json', 'r'))
    env = LeaderboardEnv(obs_configs=obs_configs, reward_configs=reward_configs,
                         terminal_configs=terminal_configs, host='localhost', port=cfg['port'],
                         seed=2021, no_rendering=False, **env_configs)
    env = RlBirdviewWrapper(env)

    exp_dir = Path('gail_experts') / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / 'controller.json', 'w') as f:
        json.dump({'controller': 'proto_top1_pp', 'ld': args.ld, 'ckpt': str(args.ckpt),
                   'K': clf.K, 'H': clf.H, 'target_speed': args.speed}, f)
    # biblioteca de protótipos (usada por gerar_video_agente_prototipo.py); copia a do treino se existir (traz as contagens)
    proto_treino = Path(args.ckpt).parent / 'prototipos.npz'
    if proto_treino.exists():
        shutil.copy(proto_treino, exp_dir / 'prototipos.npz')
    else:
        np.savez(exp_dir / 'prototipos.npz', prototypes=clf.prototypes)
    print('Salvando dataset em:', exp_dir)
    print('Ctrl+C = pula a rota atual | Ctrl+C duas vezes (2 s) = encerra tudo')
    signal.signal(signal.SIGINT, _sigint)

    for route_id in tqdm.tqdm(args.routes):
        if _estado['abortar']:
            break
        env.set_task_idx(route_id)
        episode_dir = exp_dir / ('route_%02d' % route_id) / 'ep_00'
        if episode_dir.exists():
            print(f'\n[!] {episode_dir} ja existe: pulando a rota {route_id} (apague a pasta para refazer).')
            continue
        _estado['pular'] = False
        for d in ('birdview_masks',) + (() if args.sem_cameras else ('central_rgb', 'left_rgb', 'right_rgb')):
            (episode_dir / d).mkdir(parents=True)

        obs = env.reset()
        hero = env.env._ev_handler.ego_vehicles['hero']
        agent = PrototypePursuitAgent(hero, clf, lookahead_distance=args.ld, target_speed=args.speed)

        rota_prevista = [[wp.transform.location.x, wp.transform.location.y, cmd.value]
                         for wp, cmd in hero.route_plan]
        with open(episode_dir / 'planned_route.json', 'w') as f:
            json.dump(rota_prevista, f)

        ep = {k: [] for k in ('done', 'actions', 'state', 'pose', 'command', 'pred_id', 'pred_prob', 'pred_proto')}
        motivo, detalhes, i_step, parado_desde = 'max_passos', [], 0, None
        info = {}
        while True:
            if _estado['pular']:
                motivo = 'encerrado_pelo_usuario' if _estado['abortar'] else 'pulado_pelo_usuario'
                break
            if i_step >= args.max_passos:
                motivo = 'max_passos'
                break

            action = agent.get_action(obs)
            ep['done'].append(False)
            ep['actions'].append([float(action[0]), float(action[1])])
            tf = hero.vehicle.get_transform()
            ep['pose'].append([tf.location.x, tf.location.y, np.deg2rad(tf.rotation.yaw)])
            ep['command'].append([agent.last['command']])
            ep['pred_id'].append(agent.last['id'])
            ep['pred_prob'].append(agent.last['prob'])
            ep['pred_proto'].append(np.asarray(agent.last['prototype']).tolist())

            bev = obs['birdview']
            salvar_imagem(bev[0:3], episode_dir / 'birdview_masks' / '{:0>4d}_{:0>2d}.png'.format(i_step, 0))
            if not args.sem_cameras:
                salvar_imagem(obs['central_rgb'], episode_dir / 'central_rgb' / '{:0>4d}.png'.format(i_step))
                salvar_imagem(obs['left_rgb'], episode_dir / 'left_rgb' / '{:0>4d}.png'.format(i_step))
                salvar_imagem(obs['right_rgb'], episode_dir / 'right_rgb' / '{:0>4d}.png'.format(i_step))
            ep['state'].append(obs['state'])

            obs, reward, done, info = env.step(action)
            i_step += 1

            if info['route_completion']['is_route_completed']:
                motivo = 'rota_completa'
                break
            if done:
                motivo = 'done_do_ambiente'
                detalhes = list(info.get('terminal_debug', {}).get('debug_texts', []))
                break
            v = hero.vehicle.get_velocity()
            if np.hypot(v.x, v.y) < 0.1:
                parado_desde = parado_desde if parado_desde is not None else i_step
                if (i_step - parado_desde) * 0.1 >= args.parado_s:
                    motivo = 'parado'
                    break
            else:
                parado_desde = None

        if i_step == 0:   # interrompida antes do primeiro passo: nao deixa pasta vazia
            shutil.rmtree(episode_dir.parent)
            print(f'\nrota {route_id}: {motivo} antes do primeiro passo, nada salvo.')
            continue
        pd.DataFrame(ep).to_json(episode_dir / 'episode.json')
        resultado = {'motivo': motivo, 'passos': i_step, 'detalhes': detalhes,
                     'route_completion': info.get('route_completion')}
        with open(episode_dir / 'resultado.json', 'w') as f:
            json.dump(resultado, f, indent=2, default=str)
        print(f"\nrota {route_id}: {motivo} em {i_step} passos {detalhes if detalhes else ''}")

    print(f"\nConcluido! Dados em '{exp_dir}'. Gere os videos com:\n"
          f"    python gerar_video_trajetorias.py --exp {exp_name}")


if __name__ == '__main__':
    main()
    