As seis estratégias foram avaliadas com base em 235 retornos mensais por estratégia, compreendidos entre julho de 2005 e janeiro de 2025. Inicialmente, a normalidade das distribuições foi examinada individualmente por meio do teste de Shapiro–Wilk, adotando-se nível de significância de 5%.

A tabela a seguir apresenta, para cada estratégia, a estatística W, o p-valor e a decisão do teste de Shapiro–Wilk ao nível de significância estabelecido.

| Estratégia | Estatística W do Shapiro–Wilk | p-valor | Decisão a 5% |
|---|---:|---:|---|
| Random Forest \| J75 \| target 2% \| MV | 0,9963 | 0,8547 | Não rejeita H0 de normalidade |
| Precision \| target 2% \| MV | 0,9952 | 0,6643 | Não rejeita H0 de normalidade |
| Random Forest \| J60 \| target 2% \| MV | 0,9957 | 0,7511 | Não rejeita H0 de normalidade |
| Random Forest \| J90 \| target 2% \| MV | 0,9942 | 0,5043 | Não rejeita H0 de normalidade |
| Ensemble total \| target 2% \| MV | 0,9881 | 0,0477 | Rejeita H0 de normalidade |
| Ensemble parcial \| target 2% \| MV | 0,9944 | 0,5330 | Não rejeita H0 de normalidade |

Os resultados indicaram rejeição da hipótese nula de normalidade para a estratégia Ensemble total | target 2% | MV. Para as demais estratégias, não houve evidência estatística suficiente para rejeitar a hipótese de normalidade. Como pelo menos uma das séries não apresentou aderência ao pressuposto de normalidade segundo o critério estabelecido, adotou-se uma abordagem não paramétrica para a comparação das estratégias.

Para a análise global, foi utilizado o teste de Kruskal–Wallis. A hipótese nula estabelece que não existem diferenças estatisticamente significativas entre as distribuições dos retornos mensais das estratégias, enquanto a hipótese alternativa estabelece que pelo menos uma delas apresenta comportamento distinto. O teste apresentou estatística H = 1,2158 e p-valor de 0,9434. Considerando o nível de significância de 5%, não se rejeitou a hipótese nula, não havendo evidência estatística suficiente para afirmar a existência de diferenças entre as distribuições dos retornos mensais das seis estratégias analisadas.

Como não houve rejeição da hipótese nula no teste global, não foram realizadas as comparações múltiplas por meio do pós-teste de Dunn. Esse procedimento seria empregado apenas caso o teste de Kruskal–Wallis apontasse diferença estatisticamente significativa, com o objetivo de identificar especificamente entre quais pares de estratégias ocorreriam as diferenças.

O teste de Kruskal–Wallis baseia-se na ordenação conjunta das observações em postos e, portanto, sua interpretação não se restringe à comparação de médias. Quando as distribuições apresentam formatos semelhantes, uma eventual diferença pode estar associada principalmente a alterações de localização. Quando os formatos das distribuições diferem, a rejeição da hipótese nula deve ser interpretada de maneira mais ampla, como evidência de diferença entre as distribuições. No presente estudo, entretanto, o elevado p-valor observado não forneceu evidência estatística suficiente para identificar diferenças entre as estratégias analisadas.
