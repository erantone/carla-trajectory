"""
Gera, para um experimento (pasta gail_experts/<EXPERIMENTO>/), por rota:

  1. VIDEO  video/<EXPERIMENTO>/trajetorias_route_XX.mp4
     Tres paineis por quadro:
       - Birdview com a nuvem de pontos futuros (os H proximos pontos que o carro
         realmente percorreu, no referencial do carro, como em
         figuras_trajetorias_futuras.py);
       - Mapa aproximado (segue o carro): rota prevista, caminho percorrido ate
         agora e nuvem de pontos futuros;
       - Mapa geral: rota prevista e caminho percorrido ate agora.

  2. IMAGEM video/<EXPERIMENTO>/rota_route_XX.png
     Rota prevista x rota feita pelo controlador, com o desvio lateral
     (distancia do carro ate a rota prevista) medio e maximo, e o desvio ao longo
     do tempo.

A pasta de saida usa o nome do experimento (pid, pure_pursuit_ld5, ...), igual a
ckpt/ e video/ do learn_bc.py / evaluation.py, para comparar controladores.

A rota prevista vem de gail_experts/<EXPERIMENTO>/route_XX/ep_YY/planned_route.json
(gravada pelo data_collect.py atualizado). Se faltar (coleta antiga), procura o
planned_route.json da MESMA rota em outro experimento, pois a rota e a mesma para
qualquer controlador. Se nao achar, desenha so o caminho percorrido.

Uso:
    python gerar_video_trajetorias.py                       # usa EXPERIMENTO abaixo
    python gerar_video_trajetorias.py --exp pure_pursuit_ld5
    python gerar_video_trajetorias.py --exp pid --routes 0 3 --inicio 0 --qtd 300
    python gerar_video_trajetorias.py --exp pid --sem-video  # so as imagens (rapido)
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

from extracao_trajetorias import load_episode, global_to_local
from figuras_trajetorias_futuras import local_to_bev_pixels, STEP_SECONDS

# ==========================================
# --- CONFIGURACOES GERAIS (PARAMETROS) ---
# ==========================================
EXPERIMENTO = 'pure_pursuit_ld1.5'          # pasta dentro de gail_experts/ (ex.: 'pid', 'pure_pursuit_ld5')
PASTA_DATASETS = 'gail_experts'
PASTA_SAIDA = 'video'

H = 20                       # pontos futuros (igual ao extracao_trajetorias)
STRIDE = 1                   # passo entre pontos futuros
QUADRO_INICIAL = 0
QTD_QUADROS = 0              # 0 = ate o fim do episodio
PASSO_QUADROS = 1            # 1 = todos os quadros; 2 = um a cada dois...
FPS = 10                     # a simulacao roda a 10 passos/s
RAIO_ZOOM_M = 20.0           # meia-largura do mapa aproximado, em metros
# ==========================================

NOMES_COMANDO = {-1: 'VOID', 1: 'LEFT', 2: 'RIGHT', 3: 'STRAIGHT', 4: 'LANEFOLLOW',
                 5: 'CHANGELANELEFT', 6: 'CHANGELANERIGHT'}


# --------------------------------------------------------------------------
# Leitura de dados
# --------------------------------------------------------------------------
def carregar_rota_prevista(ep_dir, raiz, nome_rota, nome_ep):
    """Devolve (rota (N,2) ou None, nome do experimento de onde veio se foi fallback)."""
    arq = ep_dir / 'planned_route.json'
    if arq.exists():
        return np.array(json.load(open(arq)), dtype=float)[:, :2], None
    for outro in sorted(raiz.glob(f'*/{nome_rota}/{nome_ep}/planned_route.json')):
        return np.array(json.load(open(outro)), dtype=float)[:, :2], outro.parents[2].name
    return None, None


def rotulo_controlador(exp_dir, exp):
    arq = exp_dir / 'controller.json'
    if not arq.exists():
        return exp
    cfg = json.load(open(arq))
    if cfg.get('controller') == 'pure_pursuit':
        return f"{exp} (Pure Pursuit, Ld={cfg.get('ld'):g} m)"
    return f"{exp} (PID)" if cfg.get('controller') == 'pid' else f"{exp} ({cfg.get('controller')})"


def desvio_lateral(pontos, rota):
    """Distancia de cada ponto (N,2) ate a polilinha da rota (M,2), em metros."""
    a, b = rota[:-1][None, :, :], rota[1:][None, :, :]
    p = pontos[:, None, :]
    d = b - a
    comp2 = np.maximum((d * d).sum(-1), 1e-12)
    t = np.clip(((p - a) * d).sum(-1) / comp2, 0.0, 1.0)
    proj = a + t[..., None] * d
    return np.sqrt(((p - proj) ** 2).sum(-1)).min(axis=1)


def futuro(poses, t):
    """Pontos futuros (mundo e local). Perto do fim do episodio devolve so os que existem."""
    idx = t + STRIDE * np.arange(1, H + 1)
    idx = idx[idx < len(poses)]
    if len(idx) == 0:
        return None, None
    mundo = poses[idx, :2]
    return mundo, global_to_local(mundo, poses[t, :2], poses[t, 2])


# --------------------------------------------------------------------------
# Imagem: rota prevista x rota feita
# --------------------------------------------------------------------------
def desenhar_rota(ax, rota, xy, titulo_extra=''):
    if rota is not None:
        ax.plot(rota[:, 0], rota[:, 1], '--', color='gray', linewidth=2.5, label='Rota prevista')
    ax.plot(xy[:, 0], xy[:, 1], '-', color='tab:blue', linewidth=1.5, label='Rota feita (controlador)')
    ax.scatter(*xy[0], marker='o', s=70, color='green', zorder=5, label='Inicio')
    ax.scatter(*xy[-1], marker='s', s=70, color='red', zorder=5, label='Fim')
    ax.set_aspect('equal', adjustable='datalim')
    ax.invert_yaxis()  # eixo y do CARLA aponta para a direita/baixo: curva a direita fica a direita
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.grid(alpha=0.3)
    ax.legend(loc='best', fontsize=8)


def salvar_imagem_rota(caminho, rotulo, nome_rota, xy, rota, cte, origem_rota):
    if cte is not None:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [2, 1]})
    else:
        fig, ax = plt.subplots(figsize=(9, 6))
        ax2 = None
    desenhar_rota(ax, rota, xy)
    tit = f"{rotulo} | {nome_rota} | {len(xy) * STEP_SECONDS:.0f} s"
    if cte is not None:
        tit += f" | desvio lateral: medio {cte.mean():.2f} m, maximo {cte.max():.2f} m"
    ax.set_title(tit, fontsize=10)
    if origem_rota:
        ax.text(0.01, 0.01, f"rota prevista copiada do experimento '{origem_rota}'",
                transform=ax.transAxes, fontsize=7, color='gray')
    if rota is None:
        ax.text(0.01, 0.01, 'rota prevista indisponivel (sem planned_route.json)',
                transform=ax.transAxes, fontsize=8, color='red')
    if ax2 is not None:
        ax2.plot(np.arange(len(cte)) * STEP_SECONDS, cte, color='tab:red')
        ax2.set_xlabel('tempo (s)')
        ax2.set_ylabel('desvio lateral (m)')
        ax2.set_title('Desvio ate a rota prevista', fontsize=10)
        ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)



# --------------------------------------------------------------------------
# Escrita de video: MP4 H.264 + yuv420p + faststart = abre em praticamente
# qualquer dispositivo (VS Code, navegador, Windows, Mac, iPhone, Android, TV)
# --------------------------------------------------------------------------
def _achar_ffmpeg():
    """ffmpeg com libx264: primeiro o do pacote imageio-ffmpeg, depois o do sistema (PATH)."""
    candidatos = []
    try:
        import imageio_ffmpeg
        candidatos.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    sistema = shutil.which('ffmpeg')
    if sistema:
        candidatos.append(sistema)
    for exe in candidatos:
        try:
            enc = subprocess.run([exe, '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=20).stdout
            if 'libx264' in enc:
                return exe
        except Exception:
            continue
    return None


class EscritorVideo:
    def __init__(self, caminho, largura, altura):
        self.caminho = str(caminho)
        self._proc = None
        self._cv = None
        exe = _achar_ffmpeg()
        if exe:
            cmd = [exe, '-y', '-loglevel', 'error',
                   '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{largura}x{altura}', '-r', str(FPS), '-i', '-',
                   '-an', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',  # H.264 exige largura/altura pares
                   '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
                   '-pix_fmt', 'yuv420p', '-profile:v', 'high', '-movflags', '+faststart',
                   self.caminho]
            self._err = tempfile.TemporaryFile()
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=self._err)
            self.codec = 'h264'
            return
        for tag in ('avc1', 'mp4v'):
            cv = cv2.VideoWriter(self.caminho, cv2.VideoWriter_fourcc(*tag), FPS, (largura, altura))
            if cv.isOpened():
                self._cv, self.codec = cv, tag
                break
        if self._cv is None:
            raise RuntimeError(f'nao foi possivel criar o video {caminho}')
        if self.codec != 'avc1':
            print('  [!] Nenhum ffmpeg com H.264 encontrado: gravando em mp4v, que o VS Code/navegador NAO abrem. '
                  'Para gerar MP4 universal rode: pip install imageio-ffmpeg  (ou instale o ffmpeg) e gere de novo.')

    def escrever(self, rgb):
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        else:
            self._cv.write(cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))

    def fechar(self):
        if self._proc is not None:
            self._proc.stdin.close()
            ret = self._proc.wait()
            if ret != 0:
                self._err.seek(0)
                raise RuntimeError('ffmpeg falhou ao gravar o video:\n' + self._err.read().decode(errors='ignore')[-800:])
            self._err.close()
        elif self._cv is not None:
            self._cv.release()


# --------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------
def gerar_video(caminho, rotulo, nome_rota, ep_dir, ep, rota, cte, frames):
    poses = ep['pose']
    xy = poses[:, :2]
    cmds = [int(np.asarray(c).reshape(-1)[0]) for c in ep['command']]

    fig = plt.figure(figsize=(17, 6.2), dpi=100)
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1, 1.2])
    ax_bev, ax_zoom, ax_geral = (fig.add_subplot(gs[0, i]) for i in range(3))
    ax_bev.set_title('Birdview + pontos futuros', fontsize=10)
    ax_bev.axis('off')
    ax_zoom.set_title('Mapa aproximado (segue o carro)', fontsize=10)
    ax_geral.set_title('Mapa geral', fontsize=10)

    bev0 = np.array(Image.open(ep_dir / 'birdview_masks' / f'{frames[0]:04d}_00.png'))
    img_bev = ax_bev.imshow(bev0)
    h_img, w_img = bev0.shape[:2]
    nuvem_bev, = ax_bev.plot([], [], 'o', color='cyan', markersize=4, label=f'futuro (H={H})')
    ev_col, ev_row = local_to_bev_pixels(np.zeros((1, 2)), w_img, h_img)
    ax_bev.scatter(ev_col, ev_row, marker='s', s=45, color='white', edgecolors='black', zorder=5)
    ax_bev.legend(loc='lower left', fontsize=7, framealpha=0.7)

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
    ax_geral.set_ylim(todos[:, 1].max() + my, todos[:, 1].min() - my)  # y invertido (como no PNG)

    percorrido_z, = ax_zoom.plot([], [], '-', color='tab:blue', linewidth=2, label='Caminho percorrido')
    nuvem_z, = ax_zoom.plot([], [], 'o', color='tab:orange', markersize=4, label='Pontos futuros')
    carro_z, = ax_zoom.plot([], [], 's', color='k', markersize=7)
    seta_z, = ax_zoom.plot([], [], '-', color='k', linewidth=2)
    percorrido_g, = ax_geral.plot([], [], '-', color='tab:blue', linewidth=2, label='Caminho percorrido')
    carro_g, = ax_geral.plot([], [], 'o', color='red', markersize=7)
    ax_zoom.legend(loc='upper right', fontsize=7)
    ax_geral.legend(loc='best', fontsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = None
    for k, t in enumerate(frames):
        bev_png = ep_dir / 'birdview_masks' / f'{t:04d}_00.png'
        if bev_png.exists():
            img_bev.set_data(np.array(Image.open(bev_png)))

        mundo, local = futuro(poses, t)
        if local is None:
            nuvem_bev.set_data([], [])
            nuvem_z.set_data([], [])
        else:
            col, row = local_to_bev_pixels(local, w_img, h_img)
            nuvem_bev.set_data(col, row)
            nuvem_z.set_data(mundo[:, 0], mundo[:, 1])

        x, y, yaw = poses[t]
        percorrido_z.set_data(xy[:t + 1, 0], xy[:t + 1, 1])
        percorrido_g.set_data(xy[:t + 1, 0], xy[:t + 1, 1])
        carro_z.set_data([x], [y])
        carro_g.set_data([x], [y])
        seta_z.set_data([x, x + 4 * np.cos(yaw)], [y, y + 4 * np.sin(yaw)])
        ax_zoom.set_xlim(x - RAIO_ZOOM_M, x + RAIO_ZOOM_M)
        ax_zoom.set_ylim(y + RAIO_ZOOM_M, y - RAIO_ZOOM_M)  # y invertido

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

    poses = ep['pose']
    xy = poses[:, :2]
    rota, origem = carregar_rota_prevista(ep_dir, raiz, nome_rota, ep_nome)
    cte = desvio_lateral(xy, rota) if rota is not None and len(rota) >= 2 else None
    if rota is None:
        print(f'  [!] {nome_rota}: sem rota prevista (rode o data_collect.py atualizado). Desenhando so o caminho percorrido.')
    elif origem:
        print(f"  -> {nome_rota}: rota prevista copiada do experimento '{origem}'.")

    if not args.sem_imagem:
        img_path = saida_dir / f'rota_{nome_rota}.png'
        salvar_imagem_rota(img_path, rotulo, nome_rota, xy, rota, cte, origem)
        print(f'  -> {img_path}')

    if not args.sem_video:
        ini = args.inicio
        if ini >= len(poses):
            print(f'  [!] {nome_rota}: episodio tem {len(poses)} quadros, inicio={ini}. Video ignorado.')
            return
        fim = len(poses) if args.qtd == 0 else min(len(poses), ini + args.qtd)
        frames = list(range(ini, fim, args.passo))
        vid_path = saida_dir / f'trajetorias_{nome_rota}.mp4'
        print(f'  -> {vid_path} ({len(frames)} quadros)...')
        gerar_video(vid_path, rotulo, nome_rota, ep_dir, ep, rota, cte, frames)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--exp', default=EXPERIMENTO, help='nome da pasta em gail_experts/ (padrao: EXPERIMENTO)')
    p.add_argument('--routes', type=int, nargs='*', default=None, help='ids das rotas (padrao: todas)')
    p.add_argument('--ep', type=int, default=0)
    p.add_argument('--inicio', type=int, default=QUADRO_INICIAL)
    p.add_argument('--qtd', type=int, default=QTD_QUADROS, help='0 = ate o fim')
    p.add_argument('--passo', type=int, default=PASSO_QUADROS)
    p.add_argument('--sem-video', action='store_true')
    p.add_argument('--sem-imagem', action='store_true')
    args = p.parse_args()

    raiz = Path(PASTA_DATASETS)
    exp_dir = raiz / args.exp
    if not exp_dir.exists():
        raise SystemExit(f'Pasta {exp_dir} nao existe. Experimentos disponiveis: '
                         f'{sorted(d.name for d in raiz.iterdir() if d.is_dir()) if raiz.exists() else []}')
    if args.routes is None:
        rotas = sorted(exp_dir.glob('route_*'))
    else:
        rotas = [exp_dir / f'route_{r:02d}' for r in args.routes]
    if not rotas:
        raise SystemExit(f'Nenhuma rota encontrada em {exp_dir}.')

    saida_dir = Path(PASTA_SAIDA) / args.exp
    saida_dir.mkdir(parents=True, exist_ok=True)
    rotulo = rotulo_controlador(exp_dir, args.exp)
    print(f'Experimento: {rotulo} | {len(rotas)} rota(s) | saida: {saida_dir}')
    for rota_dir in rotas:
        print(f'{rota_dir.name}:')
        processar_rota(rota_dir, args, exp_dir, saida_dir, rotulo, raiz)
    print(f"\nConcluido! Arquivos em '{saida_dir}'.")


if __name__ == '__main__':
    main()