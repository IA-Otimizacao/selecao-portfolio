# Estado da execução

- Estrutura isolada: concluída.
- Validação de sintaxe: concluída.
- Validação real com PETR4: concluída em 4.936 datas.
- Acordo da nova inferência com a referência corrigida de PETR4: 100% dos sinais.
- Maior diferença de probabilidade: `2,22e-16` (somente arredondamento de ponto flutuante).
- Pós-pipeline completo (operações, Markowitz, capital e comparação): validado nos 180 ativos.
- Origem das previsões usadas nessa validação: PETR4 retreinada localmente; 179 previsões corrigidas importadas como dados.
- Execução oficial, com retreino local dos outros 179 ativos: pendente.

O arquivo de previsão de PETR4 foi mantido em `resultados/01_predicoes`. Os demais arquivos estão marcados como importados e serão substituídos automaticamente pelo treinador. Os produtos agregados do teste de um ativo foram separados em `validacao_petr4`.

Na validação completa, o capital foi de R$ 100,00 para aproximadamente R$ 811,92. O legado foi de R$ 100,00 para aproximadamente R$ 9.736,21. A curva corrigida desta pasta ficou muito próxima da referência corrigida anterior (R$ 813,16), com diferença de cerca de 0,15%, causada por pequenas diferenças em preços snapshot de alguns ativos.

Para concluir o universo completo:

```bash
.venv/bin/python correcao_deslocamento/run_pipeline.py
```

O script de comparação bloqueia a geração do relatório enquanto houver ativos sem previsão corrigida.
