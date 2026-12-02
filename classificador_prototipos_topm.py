"""
Resolve as atividades de 05_classificador_prototipos_topM.ipynb com os dados REAIS
do carla-bc (real_trajectory_dataset.npz, gerado por figuras_trajetorias_futuras.py).

Ideia do notebook: em vez de regredir UMA trajetória contínua (notebook 04), a rede
decide QUAL protótipo de trajetória (obtido com k-means, notebook 03) é o mais
provável, e devolve uma distribuição de probabilidade sobre os K protótipos.
Aqui a entrada é BEV + comando, como no 04.

Atividade 1: avaliar top-1, top-3, top-5 e top-10 no dataset real.
Atividade 2: ver casos em que o protótipo correto está no top-M mas NÃO no top-1.
Atividade 3: comparar os protótipos escolhidos com a trajetória da regressão direta (04).

Pré-requisitos (na mesma pasta): baseline_regressao_direta.py e
figuras_trajetorias_futuras.py. Para a Atividade 3, rode antes o 04:
    python baseline_regressao_direta.py

Uso (modo automático: treina, avalia e gera as figuras das Atividades 1, 2 e 3):
    python classificador_prototipos_topM.py
    python classificador_prototipos_topM.py --K 32 --M 5 --epochs 30 --val-routes 8 9

Uso (NOVO, modo manual: avalia UMA BEV escolhida por você, sem retreinar).
Usa o classificador salvo pela execução automática e, se existir, a regressão do 04.
As saídas vão para figures/classificador_prototipos_manual/, com a rota e a BEV no nome:
    # passando o caminho de uma ou mais imagens BEV (pasta birdview_masks)
    python classificador_prototipos_topm.py --manual-image gail_experts/route_03/ep_00/birdview_masks/0150_00.png
    # modo interativo: digite um caminho OU "rota t" (ex.: 3 150); ENTER vazio encerra
    python classificador_prototipos_topM.py --manual
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import cv2

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Peças reaproveitadas do notebook 04 (mesmos dados, mesma divisão, mesmo backbone)
from baseline_regressao_direta import (
    load_dataset, split_indices, commands_to_idx, bev_to_uint8, ade_fde,
    predict as predict_regression, BEVTrajectoryRegressor, pick_examples, nome_cmd,
    COMMAND_TO_IDX,
)
# Conversão metros -> pixels do BEV (para desenhar trajetórias sobre a imagem) e
# leitura de uma BEV escolhida à mão (modo manual), reaproveitadas do script de figuras
from figuras_trajetorias_futuras import local_to_bev_pixels, parse_manual_entry, build_manual_sample

KS_ACURACIA = (1, 3, 5, 10)   # os k pedidos no enunciado


# --------------------------------------------------------------------------
# Protótipos (k-means) e rótulos
# --------------------------------------------------------------------------
def fit_prototypes(tau_train, K, seed=0):
    """
    k-means SOMENTE nas trajetórias de treino. Os protótipos (centros) são
    as K "formas típicas" de trajetória. Devolve o objeto KMeans (para rotular
    a validação depois), os protótipos (K, H, 2) e os rótulos do treino.
    """
    N, H, _ = tau_train.shape
    K_eff = min(K, N)
    kmeans = KMeans(n_clusters=K_eff, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(tau_train.reshape(N, -1))
    prototypes = kmeans.cluster_centers_.reshape(K_eff, H, 2).astype(np.float32)
    return kmeans, prototypes, labels.astype(np.int64)


def assign_prototypes(kmeans, tau):
    """Rótulo de cada trajetória = índice do protótipo mais próximo (distância euclidiana)."""
    return kmeans.predict(tau.reshape(len(tau), -1)).astype(np.int64)


# --------------------------------------------------------------------------
# Métricas (só numpy)
# --------------------------------------------------------------------------
def softmax_np(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_np(logits, labels):
    m = logits.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(logits - m).sum(axis=1))
    return float((lse - logits[np.arange(len(labels)), labels]).mean())


def true_label_rank(logits, labels):
    """Posição (0 = 1º lugar) que o protótipo CORRETO ocupa no ranking de probabilidade."""
    true_logit = logits[np.arange(len(labels)), labels]
    return (logits > true_logit[:, None]).sum(axis=1)


def topk_accuracy(logits, labels, ks):
    """Fração de amostras cujo protótipo correto está entre os k mais prováveis."""
    rank = true_label_rank(logits, labels)
    return {int(k): float((rank < k).mean()) for k in ks}


def candidate_errors(real, prototypes):
    """
    Erro geométrico de CADA protótipo contra cada trajetória real.
    real (N,H,2), prototypes (K,H,2) -> ADE (N,K) e FDE (N,K), em metros.
    """
    dist = np.linalg.norm(real[:, None, :, :] - prototypes[None, :, :, :], axis=-1)  # (N,K,H)
    return dist.mean(axis=2), dist[:, :, -1]


def min_error_at_M(ade_all, fde_all, logits, Ms):
    """
    minADE@M / minFDE@M: para cada amostra, olha só os M protótipos que a rede
    considera mais prováveis e fica com o MELHOR deles (o mais próximo da
    trajetória real). Mede "se um planejador escolhesse bem entre os M
    candidatos, quão perto da realidade ele chegaria?".
    """
    order = np.argsort(-logits, axis=1)
    resultado = {}
    for M in Ms:
        top = order[:, :M]
        resultado[int(M)] = {
            'minADE': float(np.take_along_axis(ade_all, top, axis=1).min(axis=1).mean()),
            'minFDE': float(np.take_along_axis(fde_all, top, axis=1).min(axis=1).mean()),
        }
    return resultado, order


def pick_hard_cases(rank, M, rng, max_cases):
    """Índices em que o protótipo correto está no top-M, mas NÃO é o 1º colocado."""
    candidatos = np.where((rank >= 1) & (rank < M))[0]
    if len(candidatos) > max_cases:
        candidatos = np.sort(rng.choice(candidatos, size=max_cases, replace=False))
    return candidatos.tolist()


# --------------------------------------------------------------------------
# Modelo: mesmo backbone do notebook 04, só muda a "cabeça" (saída)
# --------------------------------------------------------------------------
class BEVPrototypeClassifier(BEVTrajectoryRegressor):
    """
    CNN no BEV + embedding do comando (idêntico ao regressor do 04), mas a última
    camada devolve K LOGITS (um por protótipo) em vez de H*2 coordenadas.
    O softmax dos logits é a distribuição de probabilidade sobre os protótipos.
    """

    def __init__(self, K, emb_dim=16):
        super().__init__(H=1, emb_dim=emb_dim)  # H=1 só para construir; a última camada é trocada abaixo
        self.head[-1] = nn.Linear(256, K)


@torch.no_grad()
def predict_logits(model, bev_u8, cmd_idx, device, batch_size=256):
    model.eval()
    saidas = []
    for i in range(0, len(bev_u8), batch_size):
        xb = bev_u8[i:i + batch_size].to(device).float() / 255.0
        cb = cmd_idx[i:i + batch_size].to(device)
        saidas.append(model(xb, cb).cpu())
    return torch.cat(saidas).numpy()


def load_regression_model(ckpt_path, H, device, val_routes):
    """
    Carrega o regressor treinado pelo notebook 04. Devolve (modelo, y_scale), ou
    None se o checkpoint não existir ou não for compatível (o resto do script
    funciona sem ele).
    """
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.exists():
        print(f'\n(aviso) {ckpt_path} não existe: a comparação com a regressão direta '
              f'será pulada. Rode antes:  python baseline_regressao_direta.py')
        return None
    ckpt = torch.load(ckpt_path, map_location=device)
    if int(ckpt['H']) != H:
        print(f"\n(aviso) o regressor foi treinado com H={ckpt['H']}, mas o dataset tem H={H}: "
              f'comparação pulada.')
        return None

    # Comparação só é justa se a regressão NÃO treinou nas rotas que usamos para validar aqui.
    metricas_04 = ckpt_path.parent / 'metricas.json'
    if metricas_04.exists():
        val_04 = json.load(open(metricas_04)).get('val_routes')
        if val_04 != val_routes:
            print(f'\n(aviso) a regressão (04) validou nas rotas {val_04}, mas aqui a validação é '
                  f'{val_routes}. Rotas que a regressão viu no treino deixam a comparação injusta. '
                  f'Use --val-routes igual nos dois scripts.')

    reg = BEVTrajectoryRegressor(H).to(device)
    reg.load_state_dict(ckpt['state_dict'])
    return reg, float(ckpt['y_scale'])


def load_regression_predictions(ckpt_path, bev_val, cmd_val, H, device, val_routes):
    """Prediz, em metros e no formato (N, H, 2), a trajetória das amostras com o regressor do 04 (ou None)."""
    carregado = load_regression_model(ckpt_path, H, device, val_routes)
    if carregado is None:
        return None
    reg, y_scale = carregado
    return predict_regression(reg, bev_val, cmd_val, y_scale, H, device)


# --------------------------------------------------------------------------
# Figuras
# --------------------------------------------------------------------------
def plot_curves(history, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
    ep = np.arange(1, len(history['train_loss']) + 1)
    ax1.plot(ep, history['train_loss'], label='treino')
    ax1.plot(ep, history['val_loss'], label='validação')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Entropia cruzada')
    ax1.set_title('Perda do classificador de protótipos')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(ep, history['val_top1'], label='top-1')
    ax2.plot(ep, history['val_top5'], label='top-5')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Acurácia de validação')
    ax2.set_ylim(0, 1.02)
    ax2.set_title('Acurácia top-k na validação')
    ax2.legend()
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_summary(acc_val, acc_train, minerr, piso, melhor_possivel, reg_ade, save_path):
    """Esquerda: acurácia top-k x k. Direita: minADE@M x M com linhas de referência."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4))
    ks = sorted(acc_val)
    ax1.plot(ks, [acc_val[k] for k in ks], marker='o', label='validação')
    ax1.plot(ks, [acc_train[k] for k in ks], marker='o', linestyle='--', label='treino')
    ax1.set_xlabel('k')
    ax1.set_ylabel('acurácia top-k (protótipo correto entre os k mais prováveis)')
    ax1.set_ylim(0, 1.02)
    ax1.set_xticks(ks)
    ax1.set_title('Acurácia top-k', fontsize=10)
    ax1.legend()
    ax1.grid(True)

    Ms = sorted(minerr)
    ax2.plot(Ms, [minerr[M]['minADE'] for M in Ms], marker='o', label='minADE@M (melhor dos M candidatos)')
    ax2.axhline(piso, color='tab:green', linestyle='--', label='piso: protótipo correto (erro de quantização)')
    ax2.axhline(melhor_possivel, color='tab:gray', linestyle=':', label='melhor dos K protótipos (oráculo)')
    if reg_ade is not None:
        ax2.axhline(reg_ade, color='tab:orange', linestyle='-.', label='regressão direta (04)')
    ax2.set_xlabel('M (nº de candidatos)')
    ax2.set_ylabel('ADE (m)')
    ax2.set_xticks(Ms)
    ax2.set_title('Erro geométrico: melhor candidato do top-M', fontsize=10)
    ax2.legend(fontsize=7)
    ax2.grid(True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_cases(cases, M, save_path):
    """
    Uma linha por caso. Esquerda: BEV com a trajetória real (ciano) e o top-1
    (vermelho) por cima. Direita: trajetória real, os M candidatos (com
    probabilidade), o protótipo correto e, se existir, a regressão direta.
    """
    n = len(cases)
    fig, axes = plt.subplots(n, 2, figsize=(9.5, 4.0 * n), squeeze=False)
    cores = plt.cm.viridis(np.linspace(0.15, 0.85, max(M - 1, 1)))
    for row, c in enumerate(cases):
        ax_img, ax = axes[row]
        h_img, w_img = c['bev'].shape[:2]
        ax_img.imshow(c['bev'])
        col, rw = local_to_bev_pixels(c['real'], w_img, h_img)
        col1, rw1 = local_to_bev_pixels(c['protos'][0], w_img, h_img)
        ev_c, ev_r = local_to_bev_pixels(np.zeros((1, 2)), w_img, h_img)
        ax_img.plot(col, rw, color='cyan', linewidth=1.8, label='real')
        ax_img.plot(col1, rw1, color='red', linewidth=1.5, linestyle='--', label='top-1')
        ax_img.scatter(ev_c, ev_r, marker='s', s=40, color='white', edgecolors='black', zorder=5)
        ax_img.set_xlim(-0.5, w_img - 0.5)
        ax_img.set_ylim(h_img - 0.5, -0.5)
        ax_img.legend(loc='lower left', fontsize=6, framealpha=0.7)
        ax_img.set_title(c['title'], fontsize=8)
        # NOVO: arquivo exato da BEV usada nesta linha (rota/episódio/pasta/arquivo)
        ax_img.set_xlabel(f"BEV: {c['bev_label']}" if c.get('bev_label') else '', fontsize=7)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        ax.plot(c['real'][:, 0], c['real'][:, 1], color='black', marker='o', markersize=3,
                linewidth=2.5, label='trajetória real', zorder=4)
        if c['reg'] is not None:
            ade_r, _ = ade_fde(c['reg'][None], c['real'][None])
            ax.plot(c['reg'][:, 0], c['reg'][:, 1], color='tab:orange', marker='x', markersize=4,
                    linewidth=1.5, label=f'regressão direta (ADE {ade_r:.2f} m)', zorder=3)
        for r, (k, p, proto) in enumerate(zip(c['proto_ids'], c['probs'], c['protos'])):
            correto = (k == c['true_id'])
            cor = 'red' if r == 0 else cores[min(r - 1, len(cores) - 1)]
            ade_p, _ = ade_fde(proto[None], c['real'][None])
            ax.plot(proto[:, 0], proto[:, 1], color=cor, linewidth=3 if correto else 1.3,
                    linestyle='-' if correto else '--', alpha=0.95 if correto else 0.8,
                    label=f"top {r + 1}: protótipo {k} (p={p:.2f}, ADE {ade_p:.2f})"
                          + (' ← correto' if correto else ''))
        if c['true_id'] not in list(c['proto_ids']):
            ax.plot(c['true_proto'][:, 0], c['true_proto'][:, 1], color='tab:green', linewidth=2.5,
                    linestyle=':', label=f"correto: protótipo {c['true_id']} (fora do top-{M})")
        ax.scatter([0], [0], marker='s', s=50, color='k', zorder=5)
        ax.axis('equal')
        ax.set_xlabel('x local (frente, m)')
        ax.set_ylabel('y local (lateral, m)\n← esquerda (−)    direita (+) →', fontsize=8)
        ax.legend(fontsize=6, loc='best')
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Montagem dos casos
# --------------------------------------------------------------------------
def build_case(i, bev_hwc, tau_val, command_val, z_val, logits_val, probs_val, order, prototypes,
               M, reg_pred, origem, rank, bev_label=None):
    top = order[i, :M]
    return {
        'bev': bev_hwc,
        'real': tau_val[i],
        'protos': prototypes[top],
        'proto_ids': top,
        'probs': probs_val[i, top],
        'true_id': int(z_val[i]),
        'true_proto': prototypes[z_val[i]],
        'reg': None if reg_pred is None else reg_pred[i],
        'title': f'{nome_cmd(command_val[i])} | {origem} | correto no top-{int(rank[i]) + 1}',
        'bev_label': bev_label,
    }


# --------------------------------------------------------------------------
# NOVO: modo manual — você escolhe qual BEV avaliar
# --------------------------------------------------------------------------
def split_status(route_id, val_routes):
    """
    Diz se a rota da BEV estava no TREINO ou na VALIDAÇÃO de um modelo.
    Resultados em rotas de treino são otimistas: o modelo já viu aquela rota.
    """
    if val_routes is None or not isinstance(route_id, int):
        return 'desconhecido'
    return 'VALIDAÇÃO' if route_id in val_routes else 'TREINO'


def bev_label_from_path(image_path):
    """.../route_03/ep_00/birdview_masks/0150_00.png -> 'route_03/ep_00/birdview_masks/0150_00.png'"""
    p = Path(image_path)
    return f'{p.parent.parent.parent.name}/{p.parent.parent.name}/{p.parent.name}/{p.name}'


def manual_basename(sample):
    """Nome-base dos arquivos manuais: identifica rota, episódio, instante t e pasta da BEV."""
    image_path = Path(sample['image_path'])
    rid = sample['route_id']
    rota = f'route{rid:02d}' if isinstance(rid, int) else f'route{rid}'
    ep_name = image_path.parent.parent.name.replace('_', '')  # ep_00 -> ep00
    return f"manual_{rota}_{ep_name}_t{sample['t']:04d}_{image_path.parent.name}"


def evaluate_manual_bev(entry_text, ctx, args, out_dir):
    """
    Faz, para UMA BEV escolhida, o mesmo que o modo automático faz para as amostras
    de validação: top-M do classificador, protótipo correto, regressão direta,
    figura e métricas. Devolve o resumo (dict) ou None se a entrada for inválida.
    """
    H, S, device, prototypes = ctx['H'], ctx['bev_size'], ctx['device'], ctx['prototypes']
    K = len(prototypes)
    M = min(args.M, K)
    try:
        image_path = parse_manual_entry(entry_text, args)
        if Path(image_path).parent.name != 'birdview_masks':
            raise ValueError('o classificador usa a BEV: informe uma imagem da pasta birdview_masks '
                             f'(recebi a pasta {Path(image_path).parent.name!r})')
        sample = build_manual_sample(image_path, H, args.stride)
        cmd_value = sample['command']
        if cmd_value not in COMMAND_TO_IDX:
            raise ValueError(f'comando {cmd_value} fora do esperado')
    except ValueError as e:
        print(f'  ✗ {e}')
        return None

    tau = sample['future_trajectory']                                  # (H, 2): trajetória real
    img_hwc = np.transpose(sample['bev'], (1, 2, 0))                   # imagem como foi gravada
    rede_hwc = img_hwc
    if img_hwc.shape[0] != S:                                          # mesmo tamanho usado no treino
        rede_hwc = cv2.resize(np.ascontiguousarray(img_hwc), (S, S), interpolation=cv2.INTER_NEAREST)
    bev_u8 = bev_to_uint8(np.transpose(rede_hwc, (2, 0, 1))[None])     # (1, 3, S, S) uint8
    cmd_idx = torch.tensor([COMMAND_TO_IDX[cmd_value]])

    # classificador: logits -> probabilidades, ranking e protótipo correto
    logits = predict_logits(ctx['model'], bev_u8, cmd_idx, device)     # (1, K)
    probs = softmax_np(logits)
    z = np.array([int(np.linalg.norm(prototypes.reshape(K, -1) - tau.reshape(1, -1), axis=1).argmin())])
    rank = true_label_rank(logits, z)
    ade_all, fde_all = candidate_errors(tau[None], prototypes)         # (1, K)
    _, order = min_error_at_M(ade_all, fde_all, logits, [1])
    top = order[0, :M]

    # regressão direta (se o checkpoint do 04 existir)
    reg_pred = None
    if ctx['reg'] is not None:
        reg, y_scale = ctx['reg']
        reg_pred = predict_regression(reg, bev_u8, cmd_idx, y_scale, H, device)   # (1, H, 2)

    rid = sample['route_id']
    origem = (f"route_{rid:02d}, t={sample['t']:04d}" if isinstance(rid, int)
              else f"route_{rid}, t={sample['t']:04d}")
    bev_label = bev_label_from_path(sample['image_path'])
    case = build_case(0, img_hwc, tau[None], np.array([cmd_value]), z, logits, probs, order,
                      prototypes, M, reg_pred, origem, rank, bev_label=bev_label)
    base = manual_basename(sample)
    fig_path = out_dir / f'{base}.png'
    plot_cases([case], M, fig_path)

    ade_top1 = float(ade_all[0, top[0]])
    min_ade_m = float(ade_all[0, top].min())
    piso = float(ade_all[0, z[0]])
    reg_res = None
    if reg_pred is not None:
        reg_ade, reg_fde = ade_fde(reg_pred, tau[None])
        reg_res = {'ade': reg_ade, 'fde': reg_fde}
    status_clf = split_status(rid, ctx['val_routes'])
    status_reg = split_status(rid, ctx['reg_val_routes'])

    resumo = {
        'bev': bev_label, 'image_path': str(sample['image_path']), 'route_id': rid, 't': sample['t'],
        'comando': nome_cmd(cmd_value),
        'rota_no_classificador': status_clf, 'rota_na_regressao': status_reg,
        'prototipo_correto': int(z[0]), 'posicao_do_correto_no_ranking': int(rank[0]) + 1,
        'acertou_top1': bool(rank[0] == 0), 'M': M, 'correto_no_topM': bool(rank[0] < M),
        'top_M': [{'prototipo': int(k), 'prob': float(probs[0, k]), 'ade': float(ade_all[0, k])} for k in top],
        'ade_top1': ade_top1, 'min_ade_topM': min_ade_m, 'ade_prototipo_correto': piso,
        'regressao_direta': reg_res,
    }
    with open(out_dir / f'{base}.json', 'w', encoding='utf-8') as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    aviso = '  (resultado otimista: o classificador viu esta rota no treino)' if status_clf == 'TREINO' else ''
    print(f'  ✓ BEV {bev_label} | comando {nome_cmd(cmd_value)}')
    print(f'      rota no classificador: {status_clf}{aviso} | na regressão: {status_reg}')
    print(f"      protótipo correto: {int(z[0])} | posição no ranking: {int(rank[0]) + 1}"
          f"{' (acertou no top-1)' if rank[0] == 0 else ''}")
    print(f'      top-{M}: ' + ', '.join(f'{int(k)} (p={probs[0, k]:.2f})' for k in top))
    linha = (f'      ADE: top-1 {ade_top1:.3f} m | melhor dos top-{M} {min_ade_m:.3f} m | '
             f'protótipo correto {piso:.3f} m')
    if reg_res is not None:
        linha += f" | regressão {reg_res['ade']:.3f} m (FDE {reg_res['fde']:.3f} m)"
    print(linha)
    print(f'      figura: {fig_path}')
    return resumo


def run_manual_mode(args):
    """Carrega o classificador (e a regressão) já treinados e avalia as BEVs pedidas."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    clf_path = (Path(args.classifier_ckpt) if args.classifier_ckpt
                else Path(args.out_dir) / 'classificador_prototipos.pth')
    if not clf_path.exists():
        raise SystemExit(f'{clf_path} não existe. O modo manual usa o classificador já treinado; '
                         f'rode antes o modo automático:\n    python classificador_prototipos_topM.py')
    ckpt = torch.load(clf_path, map_location=device, weights_only=False)
    prototypes = np.asarray(ckpt['prototypes'], dtype=np.float32)
    K, H = len(prototypes), int(ckpt['H'])
    model = BEVPrototypeClassifier(K).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    val_routes = ckpt.get('val_routes')

    reg = load_regression_model(args.regressor_ckpt, H, device, val_routes)
    reg_val_routes = None
    metricas_04 = Path(args.regressor_ckpt).parent / 'metricas.json'
    if reg is not None and metricas_04.exists():
        reg_val_routes = json.load(open(metricas_04)).get('val_routes')

    ctx = {'model': model, 'prototypes': prototypes, 'H': H, 'device': device,
           'bev_size': int(ckpt.get('bev_size', 192)), 'reg': reg,
           'val_routes': val_routes, 'reg_val_routes': reg_val_routes}
    args.source = 'birdview'   # parse_manual_entry usa este campo para o atalho "rota t"
    out_dir = Path(args.manual_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'Modo manual: K={K} protótipos, H={H}, BEV {ctx["bev_size"]}px, dispositivo={device}')
    print(f'Rotas de validação do classificador: {val_routes} | da regressão: {reg_val_routes}')
    print(f'Saídas em {out_dir}/' + ('' if reg is not None else '  (sem regressão: checkpoint do 04 ausente)'))

    for entrada in args.manual_image or []:
        print(f'> {entrada}')
        evaluate_manual_bev(entrada, ctx, args, out_dir)

    if args.manual:
        print('\nDigite o caminho de uma imagem BEV (pasta birdview_masks), ou "rota t" (ex.: 3 150).')
        print('ENTER vazio (ou "q") encerra.')
        while True:
            try:
                entrada = input('BEV> ')
            except EOFError:
                break
            if not entrada.strip() or entrada.strip().lower() in ('q', 'sair'):
                break
            evaluate_manual_bev(entrada, ctx, args, out_dir)


# --------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='real_trajectory_dataset.npz')
    parser.add_argument('--out-dir', default='figures/classificador_prototipos')
    parser.add_argument('--K', type=int, default=32, help='nº de protótipos (k-means)')
    parser.add_argument('--M', type=int, default=5, help='nº de candidatos nas figuras top-M')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--val-routes', type=int, nargs='*', default=None)
    parser.add_argument('--regressor-ckpt', default='figures/baseline_regressao/baseline_regressao_bev.pth')
    parser.add_argument('--max-cases', type=int, default=6)
    parser.add_argument('--seed', type=int, default=4)
    # NOVO: rótulos das BEVs e modo manual (ver docstring do arquivo)
    parser.add_argument('--gail-experts-dir', default='gail_experts',
                        help='pasta com route_XX/ep_YY (usada pelo atalho "rota t" do modo manual)')
    parser.add_argument('--ep', type=int, default=0,
                        help='episódio das BEVs (rótulos das figuras e atalho "rota t"); padrão: 0')
    parser.add_argument('--stride', type=int, default=1,
                        help='stride usado ao gerar o .npz (precisa ser o mesmo no modo manual)')
    parser.add_argument('--manual-image', nargs='+', default=None, metavar='CAMINHO',
                        help='caminho(s) de BEV(s) a avaliar, ex.: '
                             'gail_experts/route_03/ep_00/birdview_masks/0150_00.png')
    parser.add_argument('--manual', action='store_true',
                        help='modo interativo: pergunta no terminal qual BEV avaliar (caminho ou "rota t")')
    parser.add_argument('--classifier-ckpt', default=None,
                        help='classificador treinado (padrão: <out-dir>/classificador_prototipos.pth)')
    parser.add_argument('--manual-out-dir', default='figures/classificador_prototipos_manual')
    args = parser.parse_args()

    # NOVO: no modo manual não carregamos o dataset nem treinamos: usamos o modelo salvo.
    if args.manual or args.manual_image:
        run_manual_mode(args)
        return

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise SystemExit(f'{dataset_path} não existe. Rode antes:\n'
                         f'    python figuras_trajetorias_futuras.py')

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- dados e divisão (a mesma do notebook 04) ----
    bev, tau, command, route_id, t_arr = load_dataset(dataset_path)
    N, H, _ = tau.shape
    train_idx, val_idx, val_routes = split_indices(N, route_id, args.val_routes)
    print(f'Dataset: {N} amostras, H={H}, dispositivo={device}')
    print(f'Treino: {len(train_idx)} | Validação: {len(val_idx)} | rotas de validação: {val_routes}')
    tau_train, tau_val = tau[train_idx], tau[val_idx]
    command_train, command_val = command[train_idx], command[val_idx]

    # ---- protótipos: k-means só no treino; rótulo da validação = protótipo mais próximo ----
    kmeans, prototypes, z_train = fit_prototypes(tau_train, args.K, seed=args.seed)
    K = len(prototypes)
    z_val = assign_prototypes(kmeans, tau_val)
    cont_train = np.bincount(z_train, minlength=K)
    print(f'K={K} protótipos | membros no treino por protótipo: '
          f'min={cont_train.min()}, mediana={int(np.median(cont_train))}, max={cont_train.max()}')
    print(f'Protótipos com menos de 5 exemplos de treino: {int((cont_train < 5).sum())}')
    np.savez(out_dir / 'prototipos.npz', prototypes=prototypes, counts_train=cont_train)

    # ---- tensores ----
    cmd_idx = torch.from_numpy(commands_to_idx(command))
    bev_u8 = bev_to_uint8(bev)
    bev_train, cmd_train = bev_u8[train_idx], cmd_idx[train_idx]
    bev_val, cmd_val = bev_u8[val_idx], cmd_idx[val_idx]
    batch_size = min(args.batch_size, len(train_idx))
    loader = DataLoader(TensorDataset(bev_train, cmd_train, torch.from_numpy(z_train)),
                        batch_size=batch_size, shuffle=True, drop_last=True)

    # ---- modelo e treino ----
    model = BEVPrototypeClassifier(K).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    print(f'Modelo: {sum(p.numel() for p in model.parameters()):,} parâmetros\n')

    history = {'train_loss': [], 'val_loss': [], 'val_top1': [], 'val_top5': []}
    best_loss, best_epoch, best_state = float('inf'), 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        soma, n_lotes = 0.0, 0
        for xb, cb, zb in loader:
            xb = xb.to(device).float() / 255.0
            cb, zb = cb.to(device), zb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, cb), zb)
            loss.backward()
            opt.step()
            soma += loss.item()
            n_lotes += 1
        logits_v = predict_logits(model, bev_val, cmd_val, device)
        val_loss = cross_entropy_np(logits_v, z_val)
        acc = topk_accuracy(logits_v, z_val, (1, min(5, K)))
        history['train_loss'].append(soma / n_lotes)
        history['val_loss'].append(val_loss)
        history['val_top1'].append(acc[1])
        history['val_top5'].append(acc[min(5, K)])
        print(f'época {epoch:>3d}/{args.epochs} | CE treino {soma / n_lotes:6.3f} | CE val {val_loss:6.3f} | '
              f'top-1 {acc[1]:.3f} | top-5 {acc[min(5, K)]:.3f}')
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f'\nMelhor época (menor CE de validação): {best_epoch}')

    # ---- Atividade 1: top-1/3/5/10 ----
    logits_val = predict_logits(model, bev_val, cmd_val, device)
    logits_train = predict_logits(model, bev_train, cmd_train, device)
    ks = [k for k in KS_ACURACIA if k <= K]
    ks_curva = list(range(1, min(10, K) + 1))
    acc_val = topk_accuracy(logits_val, z_val, ks_curva)
    acc_train = topk_accuracy(logits_train, z_train, ks_curva)
    print('\n=== Atividade 1: acurácia top-k (protótipo correto entre os k mais prováveis) ===')
    print(f"{'k':>4}{'validação':>12}{'treino':>10}")
    for k in ks:
        print(f'{k:>4}{acc_val[k]:>12.3f}{acc_train[k]:>10.3f}')
    print(f'(acaso puro: top-1 = {1 / K:.3f}; top-k = {min(1.0, k / K):.3f} para o maior k acima)')

    print('\nPor comando (validação):')
    print(f"{'comando':<20}{'n':>6}{'top-1':>8}{'top-5':>8}")
    rank_val = true_label_rank(logits_val, z_val)
    por_comando = {}
    for c in sorted(np.unique(command_val).tolist()):
        m = command_val == c
        a1, a5 = float((rank_val[m] < 1).mean()), float((rank_val[m] < min(5, K)).mean())
        por_comando[nome_cmd(c)] = {'n': int(m.sum()), 'top1': a1, 'top5': a5}
        print(f'{nome_cmd(c):<20}{int(m.sum()):>6}{a1:>8.3f}{a5:>8.3f}')

    # ---- erro geométrico: minADE@M, piso de quantização e regressão ----
    ade_all, fde_all = candidate_errors(tau_val, prototypes)
    minerr, order = min_error_at_M(ade_all, fde_all, logits_val, ks_curva)
    piso = float(ade_all[np.arange(len(z_val)), z_val].mean())
    melhor_possivel = float(ade_all.min(axis=1).mean())
    reg_pred = load_regression_predictions(args.regressor_ckpt, bev_val, cmd_val, H, device, val_routes)
    reg_ade = reg_fde = None
    if reg_pred is not None:
        reg_ade, reg_fde = ade_fde(reg_pred, tau_val)

    print('\n=== Erro geométrico na validação (metros) ===')
    print(f"{'método':<46}{'ADE':>8}{'FDE':>8}")
    if reg_ade is not None:
        print(f"{'regressão direta (04)':<46}{reg_ade:>8.3f}{reg_fde:>8.3f}")
    for M in ks:
        print(f"{f'classificador, melhor dos top-{M} (minADE/minFDE@{M})':<46}"
              f"{minerr[M]['minADE']:>8.3f}{minerr[M]['minFDE']:>8.3f}")
    fde_piso = float(fde_all[np.arange(len(z_val)), z_val].mean())
    print(f"{'piso: usar o protótipo CORRETO (quantização)':<46}{piso:>8.3f}{fde_piso:>8.3f}")
    print(f"{'oráculo: melhor dos K protótipos':<46}{melhor_possivel:>8.3f}{float(fde_all.min(axis=1).mean()):>8.3f}")

    # ---- figuras ----
    plot_curves(history, out_dir / 'curvas_de_treino.png')
    plot_summary(acc_val, acc_train, minerr, piso, melhor_possivel, reg_ade, out_dir / 'metricas_topk.png')

    probs_val = softmax_np(logits_val)
    M = min(args.M, K)

    def origem(i):
        j = val_idx[i]
        return (f'route_{int(route_id[j]):02d}, t={int(t_arr[j]):04d}'
                if route_id is not None and t_arr is not None else f'amostra {int(j)}')

    def bev_file(i):
        """Arquivo da BEV da amostra de validação i (rota/episódio/pasta/arquivo)."""
        j = val_idx[i]
        if route_id is None or t_arr is None:
            return f'amostra {int(j)}'
        return f'route_{int(route_id[j]):02d}/ep_{args.ep:02d}/birdview_masks/{int(t_arr[j]):04d}_00.png'

    def montar(indices):
        return [build_case(i, np.transpose(bev[val_idx[i]], (1, 2, 0)), tau_val, command_val, z_val,
                           logits_val, probs_val, order, prototypes, M, reg_pred, origem(i), rank_val,
                           bev_label=bev_file(i))
                for i in indices]

    def listar_bevs(indices):
        """Imprime e devolve qual BEV está em cada linha da figura."""
        linhas = []
        for n, i in enumerate(indices, start=1):
            print(f'    linha {n}: {bev_file(i)} | {nome_cmd(command_val[i])} | '
                  f'correto na posição {int(rank_val[i]) + 1}')
            linhas.append({'linha': n, 'bev': bev_file(i), 'comando': nome_cmd(command_val[i]),
                           'posicao_do_correto': int(rank_val[i]) + 1})
        return linhas

    # Atividade 2: protótipo correto no top-M, mas não no top-1
    n_dificeis = int(((rank_val >= 1) & (rank_val < M)).sum())
    print(f'\n=== Atividade 2: correto no top-{M} mas não no top-1 ===')
    print(f'{n_dificeis} de {len(rank_val)} amostras de validação ({n_dificeis / len(rank_val):.1%}) '
          f'= top-{M} ({acc_val.get(M, float((rank_val < M).mean())):.3f}) − top-1 ({acc_val[1]:.3f})')
    dificeis = pick_hard_cases(rank_val, M, rng, args.max_cases)
    bevs_dificeis = []
    if dificeis:
        plot_cases(montar(dificeis), M, out_dir / 'casos_topM_nao_top1.png')
        print(f'  {len(dificeis)} casos desenhados em {out_dir / "casos_topM_nao_top1.png"}')
        print('  BEVs usadas (uma por linha da figura):')
        bevs_dificeis = listar_bevs(dificeis)
    else:
        print('  nenhum caso desse tipo na validação (o classificador acerta no top-1 ou erra além do top-M).')

    # Atividade 3: protótipos escolhidos x regressão direta, em exemplos variados por comando
    estratificados = pick_examples(command_val, rng, per_cmd=2, max_total=6)
    plot_cases(montar(estratificados), M, out_dir / 'comparacao_regressao_prototipos.png')
    print(f'\nAtividade 3: comparação desenhada em {out_dir / "comparacao_regressao_prototipos.png"}'
          + ('' if reg_pred is not None else ' (sem a curva da regressão: checkpoint do 04 ausente)'))
    print('  BEVs usadas (uma por linha da figura):')
    bevs_comparacao = listar_bevs(estratificados)

    # ---- salvar ----
    torch.save({'state_dict': best_state, 'K': K, 'H': H, 'prototypes': prototypes,
                'command_to_idx': COMMAND_TO_IDX,
                'bev_size': int(bev.shape[-1]), 'val_routes': val_routes},   # usados pelo modo manual
               out_dir / 'classificador_prototipos.pth')
    metricas = {
        'K': K, 'M': M, 'melhor_epoca': best_epoch, 'val_routes': val_routes,
        'topk_val': {str(k): v for k, v in acc_val.items()},
        'topk_treino': {str(k): v for k, v in acc_train.items()},
        'por_comando': por_comando,
        'min_erro_em_M': {str(k): v for k, v in minerr.items()},
        'piso_quantizacao_ade': piso, 'oraculo_melhor_prototipo_ade': melhor_possivel,
        'regressao_direta': None if reg_ade is None else {'ade': reg_ade, 'fde': reg_fde},
        'casos_topM_nao_top1': {'n': n_dificeis, 'total_val': int(len(rank_val))},
        'bevs_casos_topM_nao_top1': bevs_dificeis,
        'bevs_comparacao_regressao': bevs_comparacao,
        'historico': history,
    }
    with open(out_dir / 'metricas.json', 'w') as f:
        json.dump(metricas, f, indent=2)
    print(f'\nArquivos em {out_dir}/: curvas_de_treino.png, metricas_topk.png, casos_topM_nao_top1.png, '
          f'comparacao_regressao_prototipos.png, metricas.json, prototipos.npz, classificador_prototipos.pth')


if __name__ == '__main__':
    main()