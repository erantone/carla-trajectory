"""
Resolve as atividades de 06_avaliacao_selecao_refinamento.ipynb com os dados REAIS
do carla-bc (real_trajectory_dataset.npz) e os modelos dos notebooks 04 e 05.

O notebook mostra, com trajetórias de brinquedo, quatro ideias: medir trajetórias
(ADE/FDE), SELECIONAR entre candidatos, REFINAR um protótipo e escolher um ponto-alvo
(lookahead) para um controlador Pure Pursuit. Aqui cada ideia é aplicada às amostras
de validação do projeto.

Atividade 1: ADE/FDE para lotes de trajetórias        -> ade_fde_batch (e --autoteste)
Atividade 2: tabela regressão x top-1 x melhor top-M  -> tabela_metodos.csv, comparacao_metodos.png
Atividade 3: 10 casos de sucesso e 10 de falha        -> casos_sucesso.png, casos_falha.png,
                                                         casos_para_reuniao.csv
Atividade 4: plano para o controlador (texto, na resposta). O script entrega a parte
             medível: Pure Pursuit offline contra o esterçamento do especialista
             -> pure_pursuit_vs_esterco.png

Pré-requisitos (mesma pasta): baseline_regressao_direta.py, classificador_prototipos_topM.py,
figuras_trajetorias_futuras.py e extracao_trajetorias.py. E rodar antes:
    python baseline_regressao_direta.py        (regressão, notebook 04)
    python classificador_prototipos_topM.py    (classificador, notebook 05)

Uso:
    python avaliacao_selecao_refinamento.py
    python avaliacao_selecao_refinamento.py --M 5 --criterio top1 --lookahead 5.0
    python avaliacao_selecao_refinamento.py --autoteste     # confere as contas com dados sintéticos
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cv2
import torch

from baseline_regressao_direta import (
    load_dataset, split_indices, commands_to_idx, bev_to_uint8, nome_cmd,
)
from classificador_prototipos_topm import (
    BEVPrototypeClassifier, predict_logits, load_regression_predictions, softmax_np, true_label_rank,
)
from figuras_trajetorias_futuras import local_to_bev_pixels

CURVAS = (1, 2)   # comandos LEFT e RIGHT
CORES = {'real': 'cyan', 'regressão direta': 'tab:orange', 'top-1': 'red', 'selecionado pela rota': 'lime'}


# --------------------------------------------------------------------------
# Atividade 1: ADE/FDE para lotes
# --------------------------------------------------------------------------
def ade_fde_batch(pred, target):
    """
    ADE e FDE POR AMOSTRA, em metros.
      pred, target: (N, H, 2)  (uma trajetória só, (H, 2), também é aceita; broadcasting vale:
                                (M, H, 2) contra (H, 2) compara M candidatos com um alvo)
      devolve: ade (N,), fde (N,)
    O notebook usa distances.mean() e distances[-1] para UMA trajetória; para um lote,
    distances[-1] pegaria a última AMOSTRA, não o último ponto. Aqui o último ponto é
    sempre o índice -1 do eixo do tempo.
    """
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    if pred.ndim == 2:
        pred = pred[None]
    if target.ndim == 2:
        target = target[None]
    dist = np.linalg.norm(pred - target, axis=-1)          # (N, H)
    return dist.mean(axis=1), dist[:, -1]


# --------------------------------------------------------------------------
# Seleção (notebook, seção 2): critérios SEM usar a trajetória real
# --------------------------------------------------------------------------
def route_coverage(bev_val, cand, thresh=0.5):
    """
    Critério "rota": fração dos pontos de cada candidato que cai sobre a ROTA desenhada
    no próprio BEV (canal G, índice 1; o canal R é a via e o B são as faixas).
      bev_val: (N, 3, S, S) em [0, 1];  cand: (N, M, H, 2) em metros, referencial do carro
      devolve: (N, M) em [0, 1]. Pontos fora da imagem contam como fora da rota.
    É o análogo, no projeto, do "candidato mais próximo da rota desejada" do notebook, mas
    sem olhar o gabarito: a rota que o carro deve seguir já está no BEV.
    """
    N, M, H, _ = cand.shape
    h_img, w_img = bev_val.shape[2], bev_val.shape[3]
    col, row = local_to_bev_pixels(cand.reshape(-1, 2), w_img, h_img)
    col = np.rint(col).astype(int).reshape(N, M, H)
    row = np.rint(row).astype(int).reshape(N, M, H)
    dentro = (col >= 0) & (col < w_img) & (row >= 0) & (row < h_img)
    n_idx = np.arange(N)[:, None, None]
    valores = bev_val[n_idx, 1, np.clip(row, 0, h_img - 1), np.clip(col, 0, w_img - 1)]
    return ((valores > thresh) & dentro).mean(axis=2)


# --------------------------------------------------------------------------
# Pure Pursuit (notebook, seção 4)
# --------------------------------------------------------------------------
def lookahead_points(tau, lookahead):
    """
    Ponto-alvo de cada trajetória: o primeiro ponto cuja distância ao carro é >= lookahead
    (ou o último, se a trajetória for curta). tau: (N, H, 2) -> pontos (N, 2) e índices (N,).
    Como o notebook, mas vetorizado e sem supor distâncias ordenadas (searchsorted supõe).
    """
    dist = np.linalg.norm(tau, axis=-1)                     # (N, H)
    atingiu = dist >= lookahead
    idx = np.where(atingiu.any(axis=1), atingiu.argmax(axis=1), tau.shape[1] - 1)
    return tau[np.arange(len(tau)), idx], idx


def pure_pursuit_curvature(points):
    """
    Curvatura do arco que leva o carro ao ponto-alvo (x à frente, y à DIREITA, em metros):
        kappa = 2 y / (x² + y²)
    kappa > 0 vira à direita, kappa < 0 à esquerda (mesmo sinal do 'steer' do CARLA).
    """
    x, y = points[:, 0], points[:, 1]
    d2 = x ** 2 + y ** 2
    return np.where(d2 > 1e-9, 2.0 * y / np.maximum(d2, 1e-9), 0.0)


def fit_steer_gain(kappa, steer):
    """Ganho 'a' de steer ≈ a * kappa (reta pela origem, mínimos quadrados)."""
    return float((kappa * steer).sum() / max(float((kappa ** 2).sum()), 1e-12))


def safe_corr(a, b):
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------
# Atividade 3: escolher casos de sucesso e de falha
# --------------------------------------------------------------------------
def pick_cases(ade_crit, command, route, t, n, maior_primeiro, min_gap=20):
    """
    Escolhe n amostras pelo ADE: as de MENOR erro (sucessos) ou, com maior_primeiro=True,
    as de MAIOR erro (falhas), garantindo VARIEDADE para a reunião:
      - revezando entre os tipos de comando (sem isso, os melhores seriam todos trechos retos);
      - no máximo uma amostra por janela de min_gap passos na mesma rota (quadros vizinhos
        são quase idênticos; sem isso, os 10 piores seriam 10 quadros do mesmo instante).
    Devolve uma lista de índices (pode ter menos de n se o conjunto for pequeno).
    """
    ordem = np.argsort(-ade_crit if maior_primeiro else ade_crit)
    comandos = sorted(np.unique(command).tolist(), key=lambda c: -int((command == c).sum()))
    filas = {c: [int(i) for i in ordem if command[i] == c] for c in comandos}
    ponteiro = {c: 0 for c in comandos}
    escolhidos = []

    def livre(i):
        return all(not (route[i] == route[j] and abs(int(t[i]) - int(t[j])) < min_gap) for j in escolhidos)

    while len(escolhidos) < n:
        progresso = False
        for c in comandos:
            fila = filas[c]
            while ponteiro[c] < len(fila):
                i = fila[ponteiro[c]]
                ponteiro[c] += 1
                if livre(i):
                    escolhidos.append(i)
                    progresso = True
                    break
            if len(escolhidos) >= n:
                break
        if not progresso:
            break
    return escolhidos


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def plot_comparacao(linhas, M, save_path):
    nomes = [l['metodo'] for l in linhas]
    y = np.arange(len(nomes))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.55 * len(nomes) + 1.5), sharey=True)
    for ax, chave, titulo in zip(axes, ('ade', 'fde'), ('ADE (m)', 'FDE (m)')):
        ax.barh(y, [l[chave] for l in linhas])
        ax.set_yticks(y)
        ax.set_yticklabels(nomes, fontsize=8)
        ax.set_xlabel(titulo)
        ax.set_title(f'{titulo} na validação', fontsize=10)
        ax.grid(True, axis='x')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_blend(lambdas, curva, ade_top1, ade_reg, ade_offset, save_path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(lambdas, curva, marker='o', label='top-1 + λ · (regressão − top-1)')
    ax.axhline(ade_offset, color='tab:gray', linestyle=':', label='top-1 + offset constante (oráculo)')
    ax.set_xlabel('λ  (0 = protótipo top-1, 1 = regressão)')
    ax.set_ylabel('ADE (m)')
    ax.set_title('Refinamento do protótipo com o offset da regressão', fontsize=10)
    ax.annotate(f'top-1: {ade_top1:.2f} m', (0, ade_top1), textcoords='offset points', xytext=(6, 8), fontsize=8)
    ax.annotate(f'regressão: {ade_reg:.2f} m', (1, ade_reg), textcoords='offset points', xytext=(-70, 8), fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_case_grid(items, titulo, save_path, colunas=5):
    """Cada célula: um BEV com a trajetória real e as trajetórias dos métodos por cima."""
    n = len(items)
    linhas = max(1, int(np.ceil(n / colunas)))
    fig, axes = plt.subplots(linhas, colunas, figsize=(3.6 * colunas, 3.9 * linhas), squeeze=False)
    for ax in axes.flat:
        ax.axis('off')
    for ax, it in zip(axes.flat, items):
        ax.axis('on')
        h_img, w_img = it['bev'].shape[:2]
        ax.imshow(it['bev'])
        for nome, traj in it['trajs'].items():
            if traj is None:
                continue
            c, r = local_to_bev_pixels(traj, w_img, h_img)
            ax.plot(c, r, color=CORES[nome], linestyle='--' if nome == 'top-1' else '-',
                    linewidth=2.2 if nome == 'real' else 1.2)
        ev_c, ev_r = local_to_bev_pixels(np.zeros((1, 2)), w_img, h_img)
        ax.scatter(ev_c, ev_r, marker='s', s=25, color='white', edgecolors='black', zorder=5)
        ax.set_xlim(-0.5, w_img - 0.5)
        ax.set_ylim(h_img - 0.5, -0.5)
        ax.set_title(it['title'], fontsize=7)
        ax.set_xlabel(it['label'], fontsize=6)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Line2D([0], [0], color=CORES[k], linestyle='--' if k == 'top-1' else '-') for k in CORES]
    fig.legend(handles, list(CORES), loc='lower center', ncol=len(CORES), fontsize=8)
    fig.suptitle(titulo, fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96), h_pad=3.5)   # espaço para o título (2 linhas) e o rótulo da BEV
    fig.savefig(save_path)
    plt.close(fig)


def plot_steer(kappa_val, steer_val, gain, corr, save_path):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.scatter(kappa_val, steer_val, s=6, alpha=0.4)
    xs = np.linspace(kappa_val.min(), kappa_val.max(), 50)
    ax.plot(xs, gain * xs, color='red', label=f'steer = {gain:.2f} · κ')
    ax.axhline(0, color='k', linewidth=0.5)
    ax.axvline(0, color='k', linewidth=0.5)
    ax.set_xlabel('curvatura Pure Pursuit da trajetória real, κ (1/m)   [+ = direita]')
    ax.set_ylabel('esterçamento do especialista   [+ = direita]')
    ax.set_title(f'Pure Pursuit x especialista (validação), correlação = {corr:.2f}', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Núcleo da avaliação (numpy puro: recebe as predições já calculadas)
# --------------------------------------------------------------------------
def avaliar(d, args, out_dir):
    """
    d: dicionário com
       bev_val (N,3,S,S) float; tau_val (N,H,2); command_val (N,); route_val, t_val (N,) ou None;
       prototypes (K,H,2); logits_val (N,K); reg_pred (N,H,2) ou None;
       action_val (N,2) e (tau_train, action_train) ou None; val_routes
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    bev_val, tau_val, command_val = d['bev_val'], d['tau_val'], d['command_val']
    prototypes, logits_val, reg = d['prototypes'], d['logits_val'], d['reg_pred']
    N, H, _ = tau_val.shape
    K = len(prototypes)
    M = min(args.M, K)
    arange = np.arange(N)
    route_val = d['route_val'] if d['route_val'] is not None else np.zeros(N, dtype=int)
    t_val = d['t_val'] if d['t_val'] is not None else np.arange(N)
    tem_origem = d['route_val'] is not None and d['t_val'] is not None

    # --- candidatos do classificador ---
    order = np.argsort(-logits_val, axis=1)
    top = order[:, :M]                                         # (N, M)
    cand = prototypes[top]                                     # (N, M, H, 2)
    probs = softmax_np(logits_val)
    z_val = np.linalg.norm(tau_val.reshape(N, 1, -1) - prototypes.reshape(1, K, -1), axis=2).argmin(axis=1)
    rank_val = true_label_rank(logits_val, z_val)

    # --- erro de cada candidato contra o gabarito e contra a regressão ---
    ade_cand = np.stack([ade_fde_batch(cand[:, m], tau_val)[0] for m in range(M)], axis=1)   # (N, M)

    # --- as trajetórias de cada método (N, H, 2) ---
    top1 = cand[:, 0]
    oraculo = cand[arange, ade_cand.argmin(axis=1)]
    cobertura = route_coverage(bev_val, cand)                  # (N, M); empate -> melhor posição no ranking
    sel_rota = cand[arange, cobertura.argmax(axis=1)]
    sel_reg = None
    if reg is not None:
        ade_cand_reg = np.stack([ade_fde_batch(cand[:, m], reg)[0] for m in range(M)], axis=1)
        sel_reg = cand[arange, ade_cand_reg.argmin(axis=1)]
    piso = prototypes[z_val]
    offset_oraculo = top1 + (tau_val - top1).mean(axis=1, keepdims=True)

    metodos = []   # (grupo, nome, trajetórias)
    if reg is not None:
        metodos.append(('pedidos no notebook', 'regressão direta', reg))
    metodos.append(('pedidos no notebook', 'protótipo top-1', top1))
    metodos.append(('pedidos no notebook', f'melhor dos top-{M} (oráculo: usa o gabarito)', oraculo))
    metodos.append(('seletores sem gabarito', f'top-{M} escolhido pela rota (BEV)', sel_rota))
    if sel_reg is not None:
        metodos.append(('seletores sem gabarito', f'top-{M} escolhido pela regressão', sel_reg))
        metodos.append(('refinamentos do top-1', 'top-1 + regressão (λ = 0,5)', top1 + 0.5 * (reg - top1)))
    metodos.append(('refinamentos do top-1', 'top-1 + offset constante (oráculo)', offset_oraculo))
    metodos.append(('referência', 'protótipo correto (piso de quantização)', piso))

    ade_por_metodo, linhas = {}, []
    for grupo, nome, pred in metodos:
        ade, fde = ade_fde_batch(pred, tau_val)
        ade_por_metodo[nome] = ade
        linhas.append({'grupo': grupo, 'metodo': nome, 'ade': float(ade.mean()), 'fde': float(fde.mean()), 'n': N})

    # --- Atividade 2: tabela ---
    print(f'\n=== Atividade 2: comparação de métodos (validação, N = {N}, M = {M}) ===')
    print(f"{'grupo':<26}{'método':<46}{'ADE (m)':>9}{'FDE (m)':>9}")
    for l in linhas:
        print(f"{l['grupo']:<26}{l['metodo']:<46}{l['ade']:>9.3f}{l['fde']:>9.3f}")
    with open(out_dir / 'tabela_metodos.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['grupo', 'metodo', 'ADE_m', 'FDE_m', 'n'])
        for l in linhas:
            w.writerow([l['grupo'], l['metodo'], f"{l['ade']:.4f}", f"{l['fde']:.4f}", l['n']])
    plot_comparacao(linhas, M, out_dir / 'comparacao_metodos.png')

    cmds = sorted(np.unique(command_val).tolist())
    print('\nADE por comando (m):')
    print(f"{'método':<46}" + ''.join(f'{nome_cmd(c):>18}' for c in cmds))
    print(f"{'(n)':<46}" + ''.join(f'{int((command_val == c).sum()):>18}' for c in cmds))
    por_comando = {}
    for _, nome, _ in metodos:
        vals = [float(ade_por_metodo[nome][command_val == c].mean()) for c in cmds]
        por_comando[nome] = {nome_cmd(c): v for c, v in zip(cmds, vals)}
        print(f'{nome:<46}' + ''.join(f'{v:>18.3f}' for v in vals))

    # --- refinamento: curva do offset da regressão ---
    blend = None
    if reg is not None:
        lambdas = np.linspace(0, 1, 11)
        curva = [float(ade_fde_batch(top1 + l * (reg - top1), tau_val)[0].mean()) for l in lambdas]
        melhor = int(np.argmin(curva))
        blend = {'lambdas': lambdas.tolist(), 'ade': curva, 'melhor_lambda': float(lambdas[melhor])}
        plot_blend(lambdas, curva, curva[0], curva[-1], float(ade_por_metodo['top-1 + offset constante (oráculo)'].mean()),
                   out_dir / 'refinamento_blend.png')
        print(f'\nRefinamento (top-1 + λ·(regressão − top-1)): λ=0 -> {curva[0]:.3f} m | λ=1 -> {curva[-1]:.3f} m | '
              f'melhor λ={lambdas[melhor]:.1f} -> {curva[melhor]:.3f} m  '
              f'(λ escolhido na própria validação: estimativa otimista)')

    # --- Atividade 3: sucessos e falhas ---
    nome_crit = {'top1': 'protótipo top-1', 'regressao': 'regressão direta',
                 'rota': f'top-{M} escolhido pela rota (BEV)',
                 'melhor_topM': f'melhor dos top-{M} (oráculo: usa o gabarito)'}[args.criterio]
    if nome_crit not in ade_por_metodo:
        raise SystemExit(f'--criterio {args.criterio} precisa da regressão, e o checkpoint do 04 não foi carregado.')
    ade_crit = ade_por_metodo[nome_crit]
    sucessos = pick_cases(ade_crit, command_val, route_val, t_val, args.n_casos, False, args.min_gap)
    falhas = pick_cases(ade_crit, command_val, route_val, t_val, args.n_casos, True, args.min_gap)

    def bev_label(i):
        if not tem_origem:
            return f'amostra {int(i)}'
        return f'route_{int(route_val[i]):02d}/ep_{args.ep:02d}/birdview_masks/{int(t_val[i]):04d}_00.png'

    def montar(indices):
        itens = []
        for i in indices:
            origem = (f'route_{int(route_val[i]):02d}, t={int(t_val[i]):04d}' if tem_origem else f'amostra {int(i)}')
            itens.append({
                'bev': np.transpose(bev_val[i], (1, 2, 0)),
                'trajs': {'real': tau_val[i], 'regressão direta': None if reg is None else reg[i],
                          'top-1': top1[i], 'selecionado pela rota': sel_rota[i]},
                'title': f'{origem} | {nome_cmd(command_val[i])}\nADE ({nome_crit.split(" (")[0]}) = {ade_crit[i]:.2f} m',
                'label': bev_label(i),
            })
        return itens

    linhas_csv = []
    for tipo, indices in (('sucesso', sucessos), ('falha', falhas)):
        print(f'\n=== Atividade 3: {len(indices)} casos de {tipo} (critério: ADE de "{nome_crit}") ===')
        for n_linha, i in enumerate(indices, start=1):
            print(f'  {n_linha:>2}. {bev_label(i)} | {nome_cmd(command_val[i])} | ADE {ade_crit[i]:.2f} m | '
                  f'p(top-1)={probs[i, order[i, 0]]:.2f} | correto na posição {int(rank_val[i]) + 1}')
            linhas_csv.append({
                'tipo': tipo, 'linha': n_linha, 'bev': bev_label(i),
                'route_id': int(route_val[i]) if tem_origem else '', 't': int(t_val[i]) if tem_origem else '',
                'comando': nome_cmd(command_val[i]), 'prob_top1': f'{probs[i, order[i, 0]]:.3f}',
                'posicao_do_correto': int(rank_val[i]) + 1,
                'ade_regressao': '' if reg is None else f'{ade_por_metodo["regressão direta"][i]:.3f}',
                'ade_top1': f'{ade_por_metodo["protótipo top-1"][i]:.3f}',
                'ade_melhor_topM': f'{ade_cand[i].min():.3f}',
                'ade_selecionado_rota': f'{ade_por_metodo[f"top-{M} escolhido pela rota (BEV)"][i]:.3f}',
            })
        if indices:
            plot_case_grid(montar(indices), f'{len(indices)} casos de {tipo} (critério: {nome_crit.split(" (")[0]})',
                           out_dir / f'casos_{"sucesso" if tipo == "sucesso" else "falha"}.png')
    if linhas_csv:
        with open(out_dir / 'casos_para_reuniao.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(linhas_csv[0].keys()))
            w.writeheader()
            w.writerows(linhas_csv)

    # --- Atividade 4 (parte medível): Pure Pursuit offline x esterçamento do especialista ---
    pp = None
    if d.get('action_val') is not None and d.get('tau_train') is not None:
        steer_val = d['action_val'][:, 1]
        kappa_tr = pure_pursuit_curvature(lookahead_points(d['tau_train'], args.lookahead)[0])
        gain = fit_steer_gain(kappa_tr, d['action_train'][:, 1])     # ganho calibrado SÓ no treino
        fontes = {'trajetória real': tau_val, 'protótipo top-1': top1,
                  f'top-{M} escolhido pela rota': sel_rota}
        if reg is not None:
            fontes['regressão direta'] = reg
        eh_curva = np.isin(command_val, CURVAS)
        pp = {'lookahead_m': args.lookahead, 'ganho': gain, 'fontes': {}}
        print(f'\n=== Atividade 4 (parte medível): Pure Pursuit offline, lookahead = {args.lookahead} m ===')
        print(f'ganho calibrado no treino: steer ≈ {gain:.3f} · κ')
        print(f"{'fonte da trajetória':<40}{'correlação':>11}{'MAE steer':>11}{'MAE (curvas)':>14}")
        for nome, tr in fontes.items():
            k = pure_pursuit_curvature(lookahead_points(tr, args.lookahead)[0])
            hat = np.clip(gain * k, -1, 1)
            corr = safe_corr(k, steer_val)
            mae = float(np.abs(hat - steer_val).mean())
            mae_c = float(np.abs(hat - steer_val)[eh_curva].mean()) if eh_curva.any() else float('nan')
            pp['fontes'][nome] = {'correlacao': corr, 'mae_steer': mae, 'mae_steer_curvas': mae_c}
            print(f'{nome:<40}{corr:>11.3f}{mae:>11.3f}{mae_c:>14.3f}')
        corr_real = pp['fontes']['trajetória real']['correlacao']
        if not np.isnan(corr_real) and corr_real < 0:
            print('  (aviso) correlação NEGATIVA com a trajetória real: o sinal do esterçamento está invertido '
                  'em relação a y (direita positivo). Confira as convenções antes de usar o controlador.')
        elif not np.isnan(corr_real) and corr_real < 0.5:
            print('  (aviso) correlação fraca: o Pure Pursuit com esse lookahead explica pouco do esterçamento '
                  'do especialista. Teste outros valores de --lookahead.')
        k_real = pure_pursuit_curvature(lookahead_points(tau_val, args.lookahead)[0])
        plot_steer(k_real, steer_val, gain, corr_real, out_dir / 'pure_pursuit_vs_esterco.png')
    else:
        print('\n(aviso) o .npz não tem a coluna "action": a parte medível do Pure Pursuit foi pulada.')

    metricas = {
        'M': M, 'N_validacao': int(N), 'val_routes': d.get('val_routes'), 'criterio_casos': nome_crit,
        'tabela': linhas, 'ade_por_comando': por_comando, 'refinamento_blend': blend, 'pure_pursuit': pp,
        'casos': linhas_csv,
    }
    with open(out_dir / 'metricas.json', 'w', encoding='utf-8') as f:
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    print(f'\nArquivos em {out_dir}/: tabela_metodos.csv, comparacao_metodos.png, refinamento_blend.png, '
          f'casos_sucesso.png, casos_falha.png, casos_para_reuniao.csv, pure_pursuit_vs_esterco.png, metricas.json')
    return metricas


# --------------------------------------------------------------------------
# Carregar dados e modelos (PyTorch)
# --------------------------------------------------------------------------
def carregar_predicoes(args):
    """Roda o classificador (05) e a regressão (04) nas amostras de validação."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    clf_path = Path(args.classifier_ckpt)
    if not clf_path.exists():
        raise SystemExit(f'{clf_path} não existe. Rode antes:\n'
                         f'    python classificador_prototipos_topM.py')
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise SystemExit(f'{dataset_path} não existe. Rode antes:\n'
                         f'    python figuras_trajetorias_futuras.py')
    ckpt = torch.load(clf_path, map_location=device, weights_only=False)
    prototypes = np.asarray(ckpt['prototypes'], dtype=np.float32)
    K, H = len(prototypes), int(ckpt['H'])

    bev, tau, command, route_id, t_arr = load_dataset(dataset_path)
    if tau.shape[1] != H:
        raise SystemExit(f'o dataset tem H={tau.shape[1]}, mas o classificador foi treinado com H={H}.')
    bev_size = int(ckpt.get('bev_size', bev.shape[-1]))
    if bev.shape[-1] != bev_size:
        raise SystemExit(f'o BEV do dataset tem {bev.shape[-1]} px, mas o classificador foi treinado com '
                         f'{bev_size} px. Gere o .npz com --img-size {bev_size}.')
    with np.load(dataset_path) as z:
        action = z['action'] if 'action' in z.files else None   # esterçamento do especialista

    # a mesma validação do classificador, para não avaliar em rotas que ele viu no treino
    val_routes = args.val_routes if args.val_routes is not None else ckpt.get('val_routes')
    train_idx, val_idx, val_routes = split_indices(len(tau), route_id, val_routes)
    print(f'Dataset: {len(tau)} amostras | validação: {len(val_idx)} (rotas {val_routes}) | '
          f'K={K}, H={H}, BEV {bev_size}px, dispositivo={device}')

    cmd_all = torch.from_numpy(commands_to_idx(command))
    bev_val_f = bev[val_idx]
    bev_val_u8 = bev_to_uint8(bev_val_f)
    cmd_val_t = cmd_all[val_idx]
    del bev

    model = BEVPrototypeClassifier(K).to(device)
    model.load_state_dict(ckpt['state_dict'])
    logits_val = predict_logits(model, bev_val_u8, cmd_val_t, device)
    reg_pred = load_regression_predictions(args.regressor_ckpt, bev_val_u8, cmd_val_t, H, device, val_routes)

    return {
        'bev_val': bev_val_f, 'tau_val': tau[val_idx], 'command_val': command[val_idx],
        'route_val': None if route_id is None else route_id[val_idx],
        't_val': None if t_arr is None else t_arr[val_idx],
        'prototypes': prototypes, 'logits_val': logits_val, 'reg_pred': reg_pred,
        'action_val': None if action is None else action[val_idx],
        'tau_train': tau[train_idx], 'action_train': None if action is None else action[train_idx],
        'val_routes': val_routes,
    }


# --------------------------------------------------------------------------
# Autoteste: confere as contas com dados sintéticos (não precisa de modelos treinados)
# --------------------------------------------------------------------------
def _arco(kappa, H=20, passo=0.6):
    """Trajetória em arco de curvatura kappa (>0 = direita), pontos a cada 'passo' metros."""
    s = passo * np.arange(1, H + 1)
    if abs(kappa) < 1e-9:
        return np.column_stack([s, np.zeros(H)])
    th = kappa * s
    return np.column_stack([np.sin(th) / kappa, (1 - np.cos(th)) / kappa])


def _dados_sinteticos(seed=0, n_rotas=10, passos=60, H=20, S=96, K=13):
    """Rotas sintéticas: arcos de curvatura variável, BEV com a rota desenhada e 'modelos' ruidosos."""
    rng = np.random.default_rng(seed)
    kappas_proto = np.linspace(-0.12, 0.12, K)
    prototypes = np.stack([_arco(k, H) for k in kappas_proto]).astype(np.float32)
    taus, bevs, cmds, rotas, ts, steers = [], [], [], [], [], []
    for r in range(n_rotas):
        for t in range(passos):
            k = float(rng.choice([-0.1, -0.05, 0.0, 0.0, 0.05, 0.1]))
            taus.append(_arco(k, H))
            longo = _arco(k, 70)
            c, rw = local_to_bev_pixels(longo, S, S)
            pts = np.stack([c, rw], axis=1).astype(np.int32).reshape(-1, 1, 2)
            via = np.zeros((S, S), np.uint8)
            rota = np.zeros((S, S), np.uint8)
            cv2.polylines(via, [pts], False, 255, thickness=max(2, int(26 * S / 192)))
            cv2.polylines(rota, [pts], False, 255, thickness=max(2, int(9 * S / 192)))
            bevs.append(np.stack([via, rota, np.zeros_like(via)]).astype(np.float32) / 255.0)
            cmds.append(1 if k < -0.03 else (2 if k > 0.03 else 4))
            rotas.append(r)
            ts.append(t)
            steers.append(np.clip(2.0 * k + rng.normal(0, 0.02), -1, 1))
    tau = np.stack(taus).astype(np.float32)
    bev = np.stack(bevs)
    command = np.array(cmds)
    route = np.array(rotas)
    t_arr = np.array(ts)
    action = np.column_stack([np.full(len(tau), 0.4), np.array(steers)]).astype(np.float32)
    val = route >= n_rotas - 2
    tr = ~val
    # "classificador": favorece o protótipo de curvatura parecida, com muito ruído (confunde vizinhos)
    k_est = np.array([0.0 if abs(tt[-1, 1]) < 1e-6 else 2 * tt[-1, 1] / (tt[-1, 0] ** 2 + tt[-1, 1] ** 2) for tt in tau])
    logits = -((k_est[:, None] - kappas_proto[None, :]) ** 2) / (2 * 0.03 ** 2) + rng.normal(0, 1.3, (len(tau), K))
    reg = tau + rng.normal(0, 0.25, tau.shape) * np.linspace(0.2, 1, H)[None, :, None]
    return {
        'bev_val': bev[val], 'tau_val': tau[val], 'command_val': command[val],
        'route_val': route[val], 't_val': t_arr[val], 'prototypes': prototypes,
        'logits_val': logits[val], 'reg_pred': reg[val].astype(np.float32),
        'action_val': action[val], 'tau_train': tau[tr], 'action_train': action[tr],
        'val_routes': [n_rotas - 2, n_rotas - 1],
    }


def autoteste(out_dir):
    print('=== Autoteste ===')
    rng = np.random.default_rng(0)

    # 1) ADE/FDE em lote == função do notebook, uma trajetória por vez
    def ade_fde_notebook(pred, target):
        dist = np.linalg.norm(np.asarray(pred) - np.asarray(target), axis=-1)
        return dist.mean(), dist[-1]
    a, b = rng.normal(size=(7, 25, 2)), rng.normal(size=(7, 25, 2))
    ade, fde = ade_fde_batch(a, b)
    for i in range(7):
        ref = ade_fde_notebook(a[i], b[i])
        assert abs(ade[i] - ref[0]) < 1e-12 and abs(fde[i] - ref[1]) < 1e-12
    print('ok: ADE/FDE em lote coincide com a função do notebook, amostra a amostra')
    ade, fde = ade_fde_batch(b, b)
    assert ade.max() == 0 and fde.max() == 0
    ade, fde = ade_fde_batch(b + np.array([3.0, 4.0]), b)
    assert np.allclose(ade, 5) and np.allclose(fde, 5)
    print('ok: valores conhecidos (erro 0 e erro 5 m)')
    ade, _ = ade_fde_batch(rng.normal(size=(4, 25, 2)), b[0])     # 4 candidatos contra 1 alvo
    assert ade.shape == (4,)
    print('ok: M candidatos contra um alvo (broadcasting)')

    # 2) Pure Pursuit: arco de raio R -> kappa = 1/R, sinal + à direita, - à esquerda
    for R, sinal in ((10.0, 1), (25.0, -1)):
        arco = _arco(sinal / R)[None]
        pt, _ = lookahead_points(arco, 5.0)
        assert abs(np.linalg.norm(pt[0]) - 5.0) < 0.6                # primeiro ponto a >= 5 m
        k = pure_pursuit_curvature(pt)[0]
        assert abs(k - sinal / R) < 1e-6, (k, sinal / R)
    pt, idx = lookahead_points(_arco(0.0)[None], 1000.0)             # trajetória curta: usa o último ponto
    assert idx[0] == 19
    print('ok: Pure Pursuit devolve kappa = 1/R, com sinal + à direita e - à esquerda')
    ks = rng.normal(0, 0.05, 500)
    assert abs(fit_steer_gain(ks, 2.0 * ks) - 2.0) < 1e-9
    print('ok: ajuste do ganho recupera o ganho verdadeiro')

    # 3) escolha de casos: variedade entre comandos e janelas temporais
    n = 400
    ade_x = rng.random(n)
    cmd_x = rng.choice([1, 2, 4], size=n)
    rota_x = rng.integers(0, 2, n)
    t_x = rng.integers(0, 200, n)
    for maior in (False, True):
        esc = pick_cases(ade_x, cmd_x, rota_x, t_x, 10, maior, min_gap=20)
        assert len(esc) == 10 and len(set(esc)) == 10
        for i in esc:
            for j in esc:
                if i != j:
                    assert not (rota_x[i] == rota_x[j] and abs(t_x[i] - t_x[j]) < 20)
        assert len(set(cmd_x[esc].tolist())) == 3
    print('ok: casos escolhidos são distintos, afastados no tempo e cobrem os 3 comandos')
    assert len(pick_cases(ade_x[:5], cmd_x[:5], rota_x[:5], t_x[:5], 10, False, 20)) <= 5
    print('ok: com poucas amostras devolve menos casos, sem erro')

    # 4) pipeline completo com dados sintéticos (rota desenhada no BEV, "modelos" ruidosos)
    d = _dados_sinteticos()
    args = argparse.Namespace(M=5, lookahead=5.0, criterio='top1', n_casos=10, min_gap=5, ep=0)
    m = avaliar(d, args, Path(out_dir))
    ade = {l['metodo']: l['ade'] for l in m['tabela']}
    assert ade['melhor dos top-5 (oráculo: usa o gabarito)'] <= ade['top-5 escolhido pela rota (BEV)'] <= ade['protótipo top-1'] + 1e-9, ade
    assert ade['protótipo correto (piso de quantização)'] <= ade['protótipo top-1']
    print('ok: oráculo <= seleção pela rota <= top-1 (a rota desenhada no BEV informa a escolha)')
    assert m['pure_pursuit']['fontes']['trajetória real']['correlacao'] > 0.95
    print(f'\nAutoteste concluído. Saídas de exemplo em {out_dir}/')


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='real_trajectory_dataset.npz')
    parser.add_argument('--out-dir', default='figures/avaliacao_selecao')
    parser.add_argument('--classifier-ckpt', default='figures/classificador_prototipos/classificador_prototipos.pth')
    parser.add_argument('--regressor-ckpt', default='figures/baseline_regressao/baseline_regressao_bev.pth')
    parser.add_argument('--M', type=int, default=5, help='nº de candidatos do classificador')
    parser.add_argument('--val-routes', type=int, nargs='*', default=None,
                        help='padrão: as rotas de validação salvas no checkpoint do classificador')
    parser.add_argument('--lookahead', type=float, default=5.0,
                        help='distância (m) do ponto-alvo do Pure Pursuit (o especialista usa 5 a 7,5 m)')
    parser.add_argument('--criterio', choices=['top1', 'regressao', 'rota', 'melhor_topM'], default='top1',
                        help='método cujo ADE define o que é sucesso e o que é falha')
    parser.add_argument('--n-casos', type=int, default=10)
    parser.add_argument('--min-gap', type=int, default=20,
                        help='distância mínima (em passos) entre dois casos da mesma rota')
    parser.add_argument('--ep', type=int, default=0, help='episódio das BEVs (só para os rótulos)')
    parser.add_argument('--autoteste', action='store_true',
                        help='confere as contas com dados sintéticos e sai (não precisa de modelos)')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.autoteste:
        autoteste(out_dir / '_autoteste')
        return
    dados = carregar_predicoes(args)
    avaliar(dados, args, out_dir)


if __name__ == '__main__':
    main()