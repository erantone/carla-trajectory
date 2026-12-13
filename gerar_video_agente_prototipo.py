"""
Video do agente "classificador top-1 + Pure Pursuit" (rodar_classificador_pp.py).

Mesmos tres paineis do gerar_video_trajetorias.py (birdview com a nuvem de pontos futuros,
mapa aproximado e mapa geral) MAIS um quarto painel com o protótipo escolhido para o controle:

  - qual protótipo foi o top-1 naquele quadro (indice, de quantos, e a probabilidade);
  - o formato dele: a curva do protótipo (vermelho) sobre a biblioteca de todos os
    protótipos (cinza) e sobre a trajetoria que o carro realmente fez a seguir (azul);
  - numeros do formato: classe (reto / curva suave ou acentuada, a direita ou a esquerda),
    shape do array de pontos, comprimento, velocidade implicita, ponto final, giro e raio.

O protótipo tambem aparece tracejado em vermelho no birdview e no mapa aproximado.

NAO altera o vídeo do especialista: e um script a parte (importa so funcoes auxiliares de
gerar_video_trajetorias.py, sem modifica-lo) e grava em outro arquivo:

    video/<EXPERIMENTO>/trajetorias_prototipo_route_XX.mp4     (o do especialista continua sendo
    video/<EXPERIMENTO>/trajetorias_route_XX.mp4 e rota_route_XX.png)

Uso:
    python gerar_video_agente_prototipo.py                    # usa EXPERIMENTO abaixo
    python gerar_video_agente_prototipo.py --exp top1_pp_ld5 --routes 0 2
    python gerar_video_agente_prototipo.py --exp top1_pp_ld5 --inicio 0 --qtd 300 --passo 2

So funciona para experimentos gravados por rodar_classificador_pp.py (colunas pred_*).
Para os do especialista (pid, pure_pursuit_ld5...) use gerar_video_trajetorias.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

from extracao_trajetorias import load_episode
from figuras_trajetorias_futuras import local_to_bev_pixels, STEP_SECONDS
from gerar_video_trajetorias import (carregar_rota_prevista, desvio_lateral, futuro, EscritorVideo,
                                     NOMES_COMANDO, H, STRIDE, RAIO_ZOOM_M, PASTA_DATASETS, PASTA_SAIDA)

# ==========================================
# --- CONFIGURACOES GERAIS (PARAMETROS) ---
# ==========================================
EXPERIMENTO = 'top1_pp_ld5'   # pasta dentro de gail_experts/ gravada por rodar_classificador_pp.py
QUADRO_INICIAL = 0
QTD_QUADROS = 0               # 0 = ate o fim do episodio
PASSO_QUADROS = 1
# onde procurar a biblioteca completa de protótipos (alem da copia na pasta do experimento)
PROTOTIPOS_PADRAO = 'figures/classificador_prototipos/prototipos.npz'
# ==========================================


# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------
def carregar_predicoes(ep_dir):
    """Colunas pred_* gravadas por rodar_classificador_pp.py. None se o episodio nao as tiver."""
    df = pd.read_json(ep_dir / 'episode.json')
    if 'pred_proto' not in df.columns:
        return None
    return {'proto': [np.asarray(q, dtype=float) for q in df['pred_proto']],
            'id': df['pred_id'].to_numpy(), 'prob': df['pred_prob'].to_numpy()}


def carregar_biblioteca(exp_dir, caminho, pred):
    """
    Biblioteca de protótipos para o painel de formato. Ordem de busca: --prototipos,
    <experimento>/prototipos.npz (copia gravada pelo rodar_classificador_pp.py) e
    PROTOTIPOS_PADRAO. Sem nenhum arquivo, usa so os protótipos que o agente escolheu.
    Devolve (dict id -> (H, 2), K ou None, contagens de treino ou None, descricao da origem).
    """
    candidatos = [Path(caminho)] if caminho else [exp_dir / 'prototipos.npz', Path(PROTOTIPOS_PADRAO)]
    for c in candidatos:
        if c.exists():
            d = np.load(c)
            protos = np.asarray(d['prototypes'], dtype=float)
            counts = np.asarray(d['counts_train']) if 'counts_train' in d.files else None
            return {i: protos[i] for i in range(len(protos))}, len(protos), counts, str(c)
    usados = {}
    for i, q in zip(pred['id'], pred['proto']):
        usados.setdefault(int(i), q)
    return usados, None, None, 'so os protótipos usados neste episodio'


def rotulo_agente(exp_dir, exp):
    arq = exp_dir / 'controller.json'
    if arq.exists():
        cfg = json.load(open(arq))
        if cfg.get('controller') == 'proto_top1_pp':
            return f"{exp} (rede top-1 + Pure Pursuit, Ld={cfg.get('ld'):g} m)"
    return exp


# --------------------------------------------------------------------------
# Formato do protótipo
# --------------------------------------------------------------------------
def descrever_forma(proto):
    """
    Descreve a forma de um protótipo (N, 2) no referencial do carro (x frente, y DIREITA).
    giro > 0 = curva a direita, como o steer do CARLA.
    """
    p = np.asarray(proto, dtype=float)
    seg = np.diff(np.vstack([[0.0, 0.0], p]), axis=0)          # origem -> p1 -> p2 -> ...
    comp = float(np.linalg.norm(seg, axis=1).sum())
    forma = {'n': len(p), 'comp': comp, 'x_fim': float(p[-1, 0]), 'y_fim': float(p[-1, 1]),
             'vel': comp / (len(p) * STRIDE * STEP_SECONDS), 'giro': 0.0, 'raio': None, 'classe': 'parado'}
    if comp < 0.3:
        return forma
    rumo = np.arctan2(seg[:, 1], seg[:, 0])
    k = max(1, len(rumo) // 4)                                 # media dos extremos: robusto a ruido
    giro = float(np.degrees(rumo[-k:].mean() - rumo[:k].mean()))
    forma['giro'] = giro
    if abs(giro) < 5.0:
        forma['classe'] = 'reto'
    else:
        lado = 'à direita' if giro > 0 else 'à esquerda'
        forma['classe'] = f"curva {'suave' if abs(giro) < 25.0 else 'acentuada'} {lado}"
        forma['raio'] = comp / np.radians(abs(giro))
    return forma


def montar_texto(i, prob, forma, K, counts):
    lin = [f"Protótipo {i}" + (f" de {K}" if K else "") + f"   (p = {prob:.2f})",
           f"Formato: {forma['classe']}",
           f"Pontos: shape ({forma['n']}, 2)  [x frente, y direita]",
           f"Comprimento: {forma['comp']:.1f} m   Vel. implícita: {forma['vel']:.1f} m/s",
           f"Ponto final: x = {forma['x_fim']:+.1f} m, y = {forma['y_fim']:+.1f} m",
           f"Giro total: {forma['giro']:+.0f}° (+ = direita)"
           + (f"   Raio ≈ {forma['raio']:.0f} m" if forma['raio'] else "")]
    if counts is not None and 0 <= i < len(counts) and counts.sum() > 0:
        lin.append(f"No treino: {int(counts[i])} amostras ({100 * counts[i] / counts.sum():.1f}%)")
    return '\n'.join(lin)


# --------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------
def gerar_video(caminho, rotulo, nome_rota, ep_dir, ep, rota, cte, frames, pred, biblioteca, K, counts):
    poses = ep['pose']
    xy = poses[:, :2]
    cmds = [int(np.asarray(c).reshape(-1)[0]) for c in ep['command']]

    fig = plt.figure(figsize=(21, 6.4), dpi=100)
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1.15, 0.95], height_ratios=[3, 1.5])
    ax_bev, ax_zoom, ax_geral = (fig.add_subplot(gs[:, i]) for i in range(3))
    ax_f = fig.add_subplot(gs[0, 3])
    ax_t = fig.add_subplot(gs[1, 3])
    ax_bev.set_title('Birdview + pontos futuros', fontsize=10)
    ax_bev.axis('off')
    ax_zoom.set_title('Mapa aproximado (segue o carro)', fontsize=10)
    ax_geral.set_title('Mapa geral', fontsize=10)
    ax_f.set_title('Protótipo escolhido (formato)', fontsize=10)

    # --- birdview ---
    bev0 = np.array(Image.open(ep_dir / 'birdview_masks' / f'{frames[0]:04d}_00.png'))
    img_bev = ax_bev.imshow(bev0)
    h_img, w_img = bev0.shape[:2]
    nuvem_bev, = ax_bev.plot([], [], 'o', color='cyan', markersize=4, label=f'futuro real (H={H})')
    pred_bev, = ax_bev.plot([], [], '--', color='red', linewidth=1.8, label='protótipo top-1 (rede)')
    ev_col, ev_row = local_to_bev_pixels(np.zeros((1, 2)), w_img, h_img)
    ax_bev.scatter(ev_col, ev_row, marker='s', s=45, color='white', edgecolors='black', zorder=5)
    ax_bev.legend(loc='lower left', fontsize=7, framealpha=0.7)

    # --- mapas ---
    for ax in (ax_zoom, ax_geral):
        if rota is not None:
            ax.plot(rota[:, 0], rota[:, 1], '--', color='gray', linewidth=2, label='Rota prevista')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=0.3)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
    todos = xy if rota is None else np.vstack([xy, rota])
    mx, my = 0.05 * np.ptp(todos[:, 0]) + 5, 0.05 * np.ptp(todos[:, 1]) + 5
    ax_geral.set_xlim(todos[:, 0].min() - mx, todos[:, 0].max() + mx)
    ax_geral.set_ylim(todos[:, 1].max() + my, todos[:, 1].min() - my)      # y invertido (como no PNG)
    percorrido_z, = ax_zoom.plot([], [], '-', color='tab:blue', linewidth=2, label='Caminho percorrido')
    nuvem_z, = ax_zoom.plot([], [], 'o', color='tab:orange', markersize=4, label='Pontos futuros reais')
    pred_z, = ax_zoom.plot([], [], '--', color='red', linewidth=2, label='Protótipo top-1 (rede)')
    carro_z, = ax_zoom.plot([], [], 's', color='k', markersize=7)
    seta_z, = ax_zoom.plot([], [], '-', color='k', linewidth=2)
    percorrido_g, = ax_geral.plot([], [], '-', color='tab:blue', linewidth=2, label='Caminho percorrido')
    carro_g, = ax_geral.plot([], [], 'o', color='red', markersize=7)
    ax_zoom.legend(loc='upper right', fontsize=7)
    ax_geral.legend(loc='best', fontsize=7)

    # --- painel do formato: x a frente na vertical e y a direita na horizontal (como o birdview) ---
    for pr in biblioteca.values():
        ax_f.plot(pr[:, 1], pr[:, 0], '-', color='lightgray', linewidth=0.9, zorder=1)
    ax_f.plot([], [], '-', color='lightgray', label=f'biblioteca ({len(biblioteca)})')
    real_f, = ax_f.plot([], [], '-', color='tab:blue', linewidth=1.6, zorder=2, label='futuro real')
    esc_f, = ax_f.plot([], [], '-o', color='red', linewidth=2.6, markersize=3.5, zorder=3, label='escolhido')
    ax_f.scatter([0], [0], marker='s', s=45, color='k', zorder=4)
    todos_p = np.vstack(list(biblioteca.values()))
    ax_f.set_xlim(todos_p[:, 1].min() - 1.5, todos_p[:, 1].max() + 1.5)
    ax_f.set_ylim(-1.5, todos_p[:, 0].max() + 1.5)
    ax_f.set_aspect('equal', adjustable='box')
    ax_f.grid(alpha=0.3)
    ax_f.set_xlabel('y lateral (m)   ← esquerda | direita →', fontsize=8)
    ax_f.set_ylabel('x à frente (m)', fontsize=8)
    ax_f.legend(loc='lower center', fontsize=6.5, ncol=3, framealpha=0.8)
    ax_t.axis('off')
    texto = ax_t.text(0.0, 1.0, '', va='top', ha='left', family='monospace', fontsize=8.2, transform=ax_t.transAxes)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = None
    for t in frames:
        bev_png = ep_dir / 'birdview_masks' / f'{t:04d}_00.png'
        if bev_png.exists():
            img_bev.set_data(np.array(Image.open(bev_png)))

        mundo, local = futuro(poses, t)
        if local is None:
            nuvem_bev.set_data([], [])
            nuvem_z.set_data([], [])
            real_f.set_data([], [])
        else:
            col, row = local_to_bev_pixels(local, w_img, h_img)
            nuvem_bev.set_data(col, row)
            nuvem_z.set_data(mundo[:, 0], mundo[:, 1])
            real_f.set_data(local[:, 1], local[:, 0])

        x, y, yaw = poses[t]
        pr, pid, prob = pred['proto'][t], int(pred['id'][t]), float(pred['prob'][t])
        col_p, row_p = local_to_bev_pixels(pr, w_img, h_img)
        pred_bev.set_data(col_p, row_p)
        c_, s_ = np.cos(yaw), np.sin(yaw)                                   # local -> mundo
        pred_z.set_data(x + pr[:, 0] * c_ - pr[:, 1] * s_, y + pr[:, 0] * s_ + pr[:, 1] * c_)
        esc_f.set_data(pr[:, 1], pr[:, 0])
        texto.set_text(montar_texto(pid, prob, descrever_forma(pr), K, counts))

        percorrido_z.set_data(xy[:t + 1, 0], xy[:t + 1, 1])
        percorrido_g.set_data(xy[:t + 1, 0], xy[:t + 1, 1])
        carro_z.set_data([x], [y])
        carro_g.set_data([x], [y])
        seta_z.set_data([x, x + 4 * np.cos(yaw)], [y, y + 4 * np.sin(yaw)])
        ax_zoom.set_xlim(x - RAIO_ZOOM_M, x + RAIO_ZOOM_M)
        ax_zoom.set_ylim(y + RAIO_ZOOM_M, y - RAIO_ZOOM_M)

        acel, dire = ep['actions'][t][:2]
        tit = (f"{rotulo} | {nome_rota} | quadro {t:04d} | comando: {NOMES_COMANDO.get(cmds[t], cmds[t])} | "
               f"aceleracao/freio: {acel:.2f} | direcao: {dire:.2f}")
        if cte is not None:
            tit += f" | desvio: {cte[t]:.2f} m"
        fig.suptitle(tit, fontsize=11)

        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if out is None:
            h_v, w_v = rgb.shape[:2]
            out = EscritorVideo(caminho, w_v, h_v)
        out.escrever(rgb)
    if out is not None:
        out.fechar()
    plt.close(fig)


# --------------------------------------------------------------------------
def processar_rota(rota_dir, args, exp_dir, saida_dir, rotulo, raiz):
    nome_rota = rota_dir.name
    ep_nome = f'ep_{args.ep:02d}'
    ep_dir = rota_dir / ep_nome
    if not (ep_dir / 'episode.json').exists():
        print(f'  [!] Ignorando {nome_rota}: {ep_dir}/episode.json nao encontrado.')
        return
    try:
        ep = load_episode(ep_dir)
    except ValueError as e:
        print(f'  [!] Ignorando {nome_rota}: {e}')
        return
    pred = carregar_predicoes(ep_dir)
    if pred is None:
        print(f'  [!] Ignorando {nome_rota}: sem colunas pred_* (episodio do especialista?). '
              f'Para ele use gerar_video_trajetorias.py.')
        return

    poses = ep['pose']
    rota, origem = carregar_rota_prevista(ep_dir, raiz, nome_rota, ep_nome)
    cte = desvio_lateral(poses[:, :2], rota) if rota is not None and len(rota) >= 2 else None
    if rota is None:
        print(f'  [!] {nome_rota}: sem rota prevista. Desenhando so o caminho percorrido.')
    elif origem:
        print(f"  -> {nome_rota}: rota prevista copiada do experimento '{origem}'.")

    ini = args.inicio
    if ini >= len(poses):
        print(f'  [!] {nome_rota}: episodio tem {len(poses)} quadros, inicio={ini}. Ignorado.')
        return
    fim = len(poses) if args.qtd == 0 else min(len(poses), ini + args.qtd)
    frames = list(range(ini, fim, args.passo))
    biblioteca, K, counts, origem_bib = carregar_biblioteca(exp_dir, args.prototipos, pred)
    vid_path = saida_dir / f'trajetorias_prototipo_{nome_rota}.mp4'
    print(f'  -> {vid_path} ({len(frames)} quadros; biblioteca: {origem_bib})...')
    gerar_video(vid_path, rotulo, nome_rota, ep_dir, ep, rota, cte, frames, pred, biblioteca, K, counts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', default=EXPERIMENTO, help='nome da pasta em gail_experts/ (padrao: EXPERIMENTO)')
    p.add_argument('--routes', type=int, nargs='*', default=None, help='ids das rotas (padrao: todas)')
    p.add_argument('--ep', type=int, default=0)
    p.add_argument('--inicio', type=int, default=QUADRO_INICIAL)
    p.add_argument('--qtd', type=int, default=QTD_QUADROS, help='0 = ate o fim')
    p.add_argument('--passo', type=int, default=PASSO_QUADROS)
    p.add_argument('--prototipos', default=None, help='prototipos.npz (padrao: o da pasta do experimento)')
    args = p.parse_args()

    raiz = Path(PASTA_DATASETS)
    exp_dir = raiz / args.exp
    if not exp_dir.exists():
        raise SystemExit(f'Pasta {exp_dir} nao existe. Experimentos disponiveis: '
                         f'{sorted(d.name for d in raiz.iterdir() if d.is_dir()) if raiz.exists() else []}')
    rotas = sorted(exp_dir.glob('route_*')) if args.routes is None else [exp_dir / f'route_{r:02d}' for r in args.routes]
    if not rotas:
        raise SystemExit(f'Nenhuma rota encontrada em {exp_dir}.')

    saida_dir = Path(PASTA_SAIDA) / args.exp
    saida_dir.mkdir(parents=True, exist_ok=True)
    rotulo = rotulo_agente(exp_dir, args.exp)
    print(f'Experimento: {rotulo} | {len(rotas)} rota(s) | saida: {saida_dir}')
    for rota_dir in rotas:
        print(f'{rota_dir.name}:')
        processar_rota(rota_dir, args, exp_dir, saida_dir, rotulo, raiz)
    print(f"\nConcluido! Arquivos em '{saida_dir}'.")


if __name__ == '__main__':
    main()