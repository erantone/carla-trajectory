# Notebooks didáticos - PIBIC 2026/2027

Estes notebooks acompanham os seis primeiros meses do projeto de IC sobre aprendizado por imitação com trajetórias prototípicas.

Sequência recomendada:

1. `01_trajetorias_futuras_referencial_local.ipynb`
2. `02_dataset_extracao_trajetorias.ipynb`
3. `03_kmeans_trajetorias_prototipicas.ipynb`
4. `04_baseline_regressao_direta.ipynb`
5. `05_classificador_prototipos_topM.ipynb`
6. `06_avaliacao_selecao_refinamento.ipynb`

Os notebooks usam dados sintéticos para aprendizado inicial. Depois, a aluna deve substituir os dados sintéticos pelos dados reais do grupo: BEV, comando de navegação, poses, ações e trajetórias futuras extraídas do CARLA.

Dependências recomendadas:

```bash
pip install numpy matplotlib scikit-learn torch jupyter
```

Para uso no projeto real, recomenda-se transformar as funções úteis dos notebooks em scripts dentro do repositório, por exemplo em `src/data/`, `src/models/` e `src/evaluation/`.
