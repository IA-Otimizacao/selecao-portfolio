# Piloto RF75 — target 2% — critério econômico

Este estudo é isolado do pipeline em execução. Ele lê somente os CSVs de
`data/pre_process/curated` e grava tudo em
`data/estudos/piloto_rf75_target2_economico`.

## O que muda

Somente as três alterações combinadas para o piloto:

1. **Seleção de variáveis corrigida:** remove apenas features constantes e,
   depois, redundâncias com correlação absoluta acima de 0,80. Retornos pequenos
   como `r1` não são eliminados apenas por estarem em escala decimal.
2. **Cache novo por target:** não lê o cache legado. A chave contém ativo,
   target 2%, ano, janela 75, gap 4 e versão da metodologia.
3. **Escolha econômica dos parâmetros:** a mesma grade do RF original é avaliada
   em `TimeSeriesSplit` com três validações e `gap=4`. A seleção de features é
   refeita dentro de cada fold. O score é:

   ```text
   soma do resultado_real das operações sinalizadas
   ------------------------------------------------
          total de oportunidades de validação
   ```

O sinal final continua usando limiar **0,50**, para não misturar uma quarta
alteração ao experimento. A probabilidade é salva para auditoria futura.

Se nenhum dos 27 candidatos produzir ao menos cinco sinais nas três validações
temporais, não há evidência suficiente para escolher parâmetros pelo retorno. O
ano é então registrado explicitamente como **não operar**: todas as previsões
daquele regime são zero, o motivo fica no cache e nas previsões, e o treinamento
continua. Isso evita escolher à força um modelo a partir de amostra insuficiente.

As quatro linhas finais sem futuro conhecido são removidas como observações
censuradas; não são transformadas em classe zero.

## Ativos do piloto

Foram fixados antes do resultado: ABEV3, AZUL4, B3SA3, BBDC4, BRKM5, CPLE6,
CSAN3, CSNA3, CYRE3, ECOR3, EMBR3, HYPE3, JBSS3, KLBN11 e LREN3.

## Comando completo

Enquanto o pipeline principal estiver rodando, use duas CPUs por floresta:

```bash
python correcao_deslocamento/piloto_rf75_target2_economico/run_piloto.py --n-jobs 2
```

O comando é retomável. Se o computador reiniciar, execute exatamente o mesmo
comando. Previsões são salvas a cada 250 datas e o cache econômico a cada ano.

Para usar dez ativos, sem alterar o código:

```bash
python correcao_deslocamento/piloto_rf75_target2_economico/run_piloto.py \
  --n-jobs 2 \
  --ativos ABEV3 AZUL4 B3SA3 BBDC4 BRKM5 CPLE6 CSAN3 CSNA3 CYRE3 ECOR3
```

## Acompanhar

```bash
cat data/estudos/piloto_rf75_target2_economico/progresso.json
```

Arquivos principais:

- `01_predicoes/ATIVO.csv.gz`: sinais, probabilidades, features e diagnósticos;
- `02_cache/parametros_rf75_target_1_02_economico.json`: cache exclusivamente novo;
- `03_relatorios/comparacao_sinais.csv`: comparação com o RF75 gap4 anterior,
  restrita às mesmas datas;
- `progresso.json`: ponto de retomada;
- `TREINO_CONCLUIDO.txt`: criado somente quando todos os ativos terminarem.

## Smoke test

Teste apenas as funções de seleção/escala:

```bash
python correcao_deslocamento/piloto_rf75_target2_economico/teste_smoke.py
```

Teste o fluxo real com três previsões de um ativo e saída temporária:

```bash
python correcao_deslocamento/piloto_rf75_target2_economico/run_piloto.py \
  --raiz /tmp/piloto_rf75_smoke \
  --ativos AZUL4 \
  --n-jobs 1 \
  --limite-previsoes 3
```

## Interpretação

O relatório de sinais ainda não é a simulação de capital/Markowitz. Primeiro ele
verifica se as três mudanças aumentam o retorno econômico fora da amostra em
relação ao RF75 original. Uma eventual simulação de capital deve usar exatamente
os mesmos ativos e datas para a comparação ser válida.
