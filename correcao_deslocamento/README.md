# Correção do deslocamento — RF75, alvo 2% e Markowitz

Esta pasta contém uma nova implementação isolada do experimento. Nenhum arquivo daqui importa funções de `src/`, `scripts/` ou dos notebooks antigos. Os códigos antigos são usados apenas indiretamente como fonte de dados: arquivos `curated`, preços, cache de hiperparâmetros e a curva de capital legada para comparação.

## Regra temporal corrigida

- treino: 75 observações, índices `[i, i + 74]`;
- o alvo da última observação precisa dos quatro pregões seguintes;
- teste: índice `i + 75 + 4`;
- entrada econômica: abertura do pregão posterior ao sinal;
- saída: alvo de 2% ou fechamento do quarto pregão;
- diversificação: Markowitz long-only de mínima variância, covariância amostral com 60 observações;
- capital inicial: R$ 100.

## Arquivos

1. `01_treinar_rf75.py`: walk-forward do Random Forest e seleção local de atributos.
2. `02_preparar_operacoes.py`: cria sinais investíveis e retornos das operações.
3. `03_markowitz_min_variancia.py`: calcula os pesos diários.
4. `04_simular_capital.py`: distribui e acumula o capital.
5. `05_comparar_capitais.py`: compara a curva corrigida com a curva legada.
6. `comparacao_capital.ipynb`: análise visual e financeira das duas curvas.
7. `run_pipeline.py`: orquestrador das cinco etapas.

O arquivo `00_importar_predicoes_para_validacao.py` é apenas um acelerador de QA: ele lê previsões corrigidas já existentes como dados para testar o pós-pipeline novo. Ele não faz parte da execução oficial. O treinador identifica esses arquivos e os substitui quando o universo for efetivamente retreinado.

## Execução

Use o ambiente do projeto, que contém `PyPortfolioOpt`:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline.py
```

Para validar rapidamente o fluxo com poucos ativos:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline.py --ativos PETR4 VALE3
```

Esse modo reduzido serve somente como teste técnico e não deve ser comparado com o capital legado, que usa o universo completo. Para retomar após um treino já concluído:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline.py --iniciar-em 2
```

O treino salva um arquivo por ativo e pula arquivos concluídos. Assim, uma execução interrompida pode ser retomada sem recalcular ativos completos.

A etapa 5 também confere se todos os ativos de `curated` possuem previsões. Se o universo estiver incompleto, ela bloqueia a comparação em vez de produzir uma conclusão enganosa.

## Independência

Os únicos caminhos externos lidos são:

- `data/pre_process/curated`: dados de treinamento e preços já preparados;
- `data/train/params_cache.json`: hiperparâmetros encontrados anteriormente; parâmetros ausentes são pesquisados pela implementação local;
- `data/tecnicas/.../RandomForest_75_target_1_02.csv`: somente a curva legada usada na comparação.

Todos os resultados novos são gravados em `correcao_deslocamento/resultados`.

## Experimento original completo

Para repetir todas as técnicas, janelas, alvos, ensembles e carteiras usando o pipeline original com saídas isoladas, consulte [PIPELINE_COMPLETO.md](PIPELINE_COMPLETO.md). O executor correspondente é `run_pipeline_original_completo.py`.
