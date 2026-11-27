# Teste rápido de hiperparâmetros — RF75, target 2%, gap 4

Esta pasta é isolada: não altera nem importa `src`, o piloto econômico anterior
ou o pipeline que já está em execução. Ela apenas lê os dados prontos e as
previsões baseline existentes.

## O que o teste faz

1. Usa os 10 ativos definidos previamente em `config.py`.
2. Em 2015–2019, avalia cada configuração no último pregão de cada mês. Cada
   previsão usa exatamente 75 observações passadas, separadas do teste por um
   gap de 4 pregões.
3. Preserva a seleção de features do piloto: as features são escolhidas na
   primeira janela disponível de cada ano. Imputação e escala são ajustadas
   novamente em cada janela de treino, sem olhar o teste.
4. Escolhe **uma única configuração global**, atribuindo o mesmo peso aos 10
   ativos. O critério é retorno líquido de 10 bps por oportunidade; acurácia não
   escolhe o vencedor.
5. Congela a escolha e só então gera previsões rolling diárias de 2020–2025.
6. Compara o vencedor e o RF75 baseline nas mesmas datas e separa 2020–2022 de
   2023–2025.

As árvores foram fixadas em 100, o mesmo valor usado para comparar os candidatos
somente no período antigo. O grid testa profundidades rasas,
`min_samples_leaf` entre 3 e 10, variações de `max_features`/balanceamento e uma
referência profunda. Isso evita repetir o grid antigo, no qual `None`, 10 e 20
eram quase sempre a mesma árvore em janelas de apenas 75 exemplos.

## Teste rápido do código

```bash
cd /Users/ercibrito/Documents/selecao-portfolio/correcao_deslocamento/teste_rf75_hiperparametros_rapido
python teste_smoke.py
```

## Execução completa (não iniciada automaticamente)

```bash
cd /Users/ercibrito/Documents/selecao-portfolio/correcao_deslocamento/teste_rf75_hiperparametros_rapido
python -u run_teste.py --n-jobs 1
```

O mesmo comando pode ser repetido após desligamento/reinício: arquivos completos
são pulados e cada ativo continua das datas já gravadas. `--n-jobs 1` é o padrão
recomendado: como cada RF é muito pequeno, o paralelismo interno acrescentou mais
custo do que velocidade no teste medido nesta máquina.

Para executar as etapas separadamente:

```bash
python -u treinar.py --fase validacao --n-jobs 1
python -u treinar.py --fase holdout --n-jobs 1
python avaliar.py
python capital.py
```

Resultados novos são gravados somente em:

`data/estudos/teste_rf75_hiperparametros_rapido/`

- `01_validacao_2015_2019/`: previsões mensais de cada candidato;
- `02_cache_target_1.02/escolha_global.json`: vencedor congelado e auditoria;
- `03_predicoes_holdout_2020_2025/`: previsões diárias do vencedor;
- `04_relatorios/`: ranking da validação e comparação pareada com o baseline;
- `05_capital_mv75/`: operações, pesos, curvas e resumo do capital para o
  vencedor e o baseline, nos mesmos ativos, preços e datas;
- `CONCLUIDO.txt`: criado somente depois que treino, avaliação e capital terminarem.

O capital usa permanência de quatro pregões, sinal defasado em um dia e mínima
variância com 75 preços anteriores, incluindo o histórico pré-2020. Ele começa em
R$ 100 e compara apenas este piloto de 10 ativos; portanto, seu valor absoluto
não deve ser comparado diretamente aos cerca de R$ 800 do estudo completo, que
usa outro universo e outro período inicial.

Estimativa medida: aproximadamente 15–25 minutos com o computador livre; pode
demorar mais se o pipeline principal estiver consumindo CPU. A validação tem cerca
de 3.000 ajustes pequenos; o holdout, cerca de 13.000 ajustes apenas do vencedor.

