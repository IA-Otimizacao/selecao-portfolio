# Pós-processamento corrigido do experimento completo

Esta pasta audita os 172 pares de previsões já treinadas e transforma os 170
ativos com o conjunto completo de modelos em sinais,
três formas de alocação, 108 curvas de capital e um novo ranking. O treinamento
de quase 24 horas **não é repetido nem alterado**.

As saídas são gravadas separadamente em:

```text
data/experimentos/correcao_deslocamento_completo/
└── data/pos_processamento_corrigido/
```

## O que foi corrigido

1. **Ensemble total:** exige os nove votos positivos
   (`RNA`, `Random Forest` e `SVC` nas janelas 60, 75 e 90).
2. **Ensemble parcial:** 55% de nove agora significa pelo menos cinco votos,
   usando `ceil(9 × 0,55) = 5`, e continua exigindo um voto de cada família.
3. **Ensemble por precisão:** a precisão da janela é ligada à previsão OOS
   realmente correspondente. A ligação usa a ordem causal dentro de
   ativo/target/janela/modelo e exige que o treino termine antes da previsão.

As nove técnicas individuais preservam todas as suas previsões válidas: a
janela 60 começa antes da 75, e a 75 antes da 90. Já os ensembles só são
habilitados a partir das datas em que os nove componentes estão presentes.
Assim, formar o ensemble não corta o início legítimo das curvas individuais.

Em termos simples: a primeira linha de precisão de cada combinação é usada
na primeira previsão feita depois daquela janela, a segunda na segunda, e assim
por diante. Se uma janela termina no mesmo dia da previsão ou depois dela, a
execução para em vez de aceitar um dado do futuro.

O ensemble por precisão continua escolhendo pela precisão *in-sample*. Ele
deixa de olhar o futuro, mas essa característica metodológica fica registrada
nos relatórios.

O LOGG3 fica explicitamente fora do universo comum: no período em que o
preprocessamento o marcou como integrante do Ibovespa há somente 71 pregões,
portanto não existem as janelas 75 e 90. Ele não recebe votos artificiais e a
exclusão é registrada em `01_auditoria/ativos_excluidos_universo.csv`. O SUBA3
também fica fora: embora possua os 27 grupos, as únicas previsões da janela 90
caem na cauda sem resultado futuro observável, logo não existe uma data válida
em que os nove modelos possam votar.

## Capital comparável

Todas as estratégias usam a mesma máquina econômica:

- sinal no dia `t` e compra na abertura de `t+1`;
- alvo observado nas máximas de até quatro pregões;
- venda no fechamento do quarto pregão quando o alvo não é atingido;
- nenhuma segunda posição no mesmo ativo enquanto ele já está comprado;
- estratégia `1/n`, com pesos iguais;
- máximo Sharpe long-only com 75 preços anteriores e taxa livre de risco de 2%;
- mínima variância long-only com 75 preços anteriores;
- histórico anterior ao primeiro sinal disponível para as duas otimizações;
- capital inicial de R$ 100.

Para manter comparabilidade com o simulador original, uma data do calendário
global sem linha elegível para determinado ativo consome um dia da posição com
retorno neutro. A regra deixou de ser silenciosa: cada ocorrência é contada no
resumo do cenário (`ocorrencias_posicao_sem_linha_do_ativo`).

As otimizações não fazem o teste "perder" outros 75 pregões. Para calcular os
pesos em cada data, elas buscam os 75 fechamentos que já tinham acontecido antes
daquela decisão, inclusive o histórico anterior ao começo dos sinais. Esses
preços nunca incluem datas futuras. O máximo Sharpe estima retorno esperado e
covariância; a mínima variância usa somente a covariância.

São comparadas as nove técnicas individuais e os três ensembles nos três
targets e nas três alocações, totalizando `12 × 3 × 3 = 108` curvas.

## Verificação rápida

Antes da execução completa:

```bash
cd /Users/ercibrito/Documents/selecao-portfolio
.venv/bin/python -u \
  correcao_deslocamento/pos_processamento_corrigido/run_pipeline.py --smoke
```

Para apenas conferir os comandos:

```bash
.venv/bin/python -u \
  correcao_deslocamento/pos_processamento_corrigido/run_pipeline.py --dry-run
```

## Execução completa

```bash
cd /Users/ercibrito/Documents/selecao-portfolio
caffeinate -dimsu .venv/bin/python -u \
  correcao_deslocamento/pos_processamento_corrigido/run_pipeline.py --fase tudo
```

O mesmo comando pode ser repetido depois de uma interrupção. Os sinais e os
cenários de capital completos são pulados, e somente o que estiver faltando é
processado novamente.

Também é possível executar separadamente:

```bash
.venv/bin/python -u \
  correcao_deslocamento/pos_processamento_corrigido/run_pipeline.py --fase sinais

.venv/bin/python -u \
  correcao_deslocamento/pos_processamento_corrigido/run_pipeline.py --fase capital
```

Os logs ficam em `data/pos_processamento_corrigido/logs/` dentro do experimento.

## Resultados esperados

```text
01_auditoria/       validações causais e contagens
02_sinais/          componentes e três ensembles por ativo
03_operacoes/       sinais investíveis e retornos da operação
04_pesos_mv75/      36 pesos de mínima variância já calculados
04_pesos_alocacoes/ pesos de 1/n e máximo Sharpe
05_capital/         curvas por estratégia/target/alocação
06_relatorios/      rankings por alocação e ranking completo dos 108 cenários
SINAIS_CONCLUIDOS.txt
CAPITAL_CONCLUIDO.txt
CONCLUIDO.txt        criado somente ao terminar todas as fases
```

## Comando que não deve ser usado

Não execute:

```bash
correcao_deslocamento/run_pipeline_original_completo.py --etapa ensemble
```

Esse caminho chama o pós-processamento legado com o alinhamento temporal e a
regra de 55% incorretos. O treinamento original pode ser preservado; somente o
pós-processamento deve passar pelo executor desta pasta.
